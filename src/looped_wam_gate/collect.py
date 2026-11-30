"""Collect All-Depth Local Oracle tensors from a frozen LoopWAM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .loop_runner import run_coda, run_core, run_prelude
from .oracle import beta_from_improvements, per_sample_action_loss


def _payload_and_tokens(model, sample):
    inp = model.build_inputs(sample, tiled=False)
    clean, action = inp["input_latents"], inp["action"]
    batch = clean.shape[0]
    noise_video = torch.randn_like(clean)
    noise_action = torch.randn_like(action)
    timestep_video = model.train_video_scheduler.sample_training_t(batch, model.device, clean.dtype)
    timestep_action = model.train_action_scheduler.sample_training_t(batch, model.device, action.dtype)
    noisy_video = model.train_video_scheduler.add_noise(clean, noise_video, timestep_video)
    noisy_action = model.train_action_scheduler.add_noise(action, noise_action, timestep_action)
    target_video = model.train_video_scheduler.training_target(clean, noise_video, timestep_video)
    target_action = model.train_action_scheduler.training_target(action, noise_action, timestep_action)
    prefix = inp["first_frame_latents"]
    if prefix is not None:
        noisy_video[:, :, :1] = prefix
        target_video = target_video[:, :, 1:]
    tpf = (noisy_video.shape[-2] // model.video_expert.patch_size[1]) * (
        noisy_video.shape[-1] // model.video_expert.patch_size[2])
    split_attention = bool(getattr(model, "split_training_attention", False))
    mask = None if split_attention else model._build_mot_attention_mask(
        (noisy_video.shape[-3] // model.video_expert.patch_size[0]) * tpf,
        noisy_action.shape[1], tpf, noisy_video.device)
    video, t_video, t_mod_video, context_video, context_mask_video, freqs_video, f_video, h_video, w_video, _ = model.video_expert.prepare(
        x=noisy_video, timestep=timestep_video, context=inp["context"],
        context_mask=inp["context_mask"], action=action,
        fuse_vae_embedding_in_latents=inp["fuse_vae_embedding_in_latents"])
    video = model.add_geometry(video, None, tpf)
    action_tokens, _, t_mod_action, context_action, context_mask_action, freqs_action = model.action_expert.prepare(
        action_tokens=noisy_action, timestep=timestep_action,
        context=inp["context"], context_mask=inp["context_mask"])
    payload = dict(
        video_freqs=freqs_video, action_freqs=freqs_action,
        video_t_mod=t_mod_video, action_t_mod=t_mod_action,
        video_context=context_video, video_context_mask=context_mask_video,
        action_context=context_action, action_context_mask=context_mask_action,
        attention_mask=mask,
        first_frame_tokens=tpf if split_attention else None,
    )
    sigma = timestep_action.float() / float(model.train_action_scheduler.num_train_timesteps)
    action_weight = model.train_action_scheduler.training_weight(timestep_action)
    return {
        "video": video, "action": action_tokens, "payload": payload,
        "t_video": t_video, "f_video": f_video, "h_video": h_video, "w_video": w_video,
        "prefix": prefix, "target_action": target_action, "target_video": target_video,
        "action_is_pad": inp["action_is_pad"], "sigma": sigma,
        "action_weight": action_weight, "timestep_action": timestep_action,
    }


@torch.no_grad()
def collect_batch(model, sample, action_tokens=32):
    """Run four cores, coda from each depth, return detached CPU tensors."""
    model.eval()
    packed = _payload_and_tokens(model, sample)
    video, action, payload = packed["video"], packed["action"], packed["payload"]
    video, action = run_prelude(model.mot, video, action, payload)
    hiddens, losses = [], []
    for _loop in (1, 2, 3, 4):
        video, action = run_core(model.mot, video, action, payload)
        hiddens.append(action[:, :action_tokens].detach())
        coda_v, coda_a = run_coda(model.mot, video, action, payload)
        pred_video = model.video_expert.post(coda_v, packed["t_video"], packed["f_video"], packed["h_video"], packed["w_video"])
        pred_action = model.action_expert.post(coda_a)
        del pred_video
        losses.append(per_sample_action_loss(
            pred_action, packed["target_action"], packed["action_is_pad"],
            packed["action_weight"], getattr(model, "loss_lambda_action", 1.0)))
    stacked_h = torch.stack(hiddens, dim=1)
    stacked_l = torch.stack(losses, dim=1)
    delta = stacked_h[:, 1:] - stacked_h[:, :-1]
    episode = sample.get("episode_id")
    task = sample.get("task_id")
    if episode is None:
        episode = torch.full((stacked_l.shape[0],), -1, dtype=torch.long)
    if task is None:
        task = torch.full((stacked_l.shape[0],), -1, dtype=torch.long)
    episode = torch.as_tensor(episode).reshape(-1)
    task = torch.as_tensor(task).reshape(-1)
    return {
        "action_hidden": stacked_h[:, :3].detach().cpu(),
        "action_delta": delta[:, :2].detach().cpu(),
        "losses": stacked_l.detach().cpu(),
        "sigma": packed["sigma"].detach().cpu(),
        "episode_id": episode.cpu(),
        "task_id": task.cpu(),
        "timestep": packed["timestep_action"].detach().cpu(),
    }


def save_shard(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = records[0].keys()
    packed = {key: torch.cat([row[key] for row in records], dim=0) for key in keys}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(packed, tmp)
    tmp.replace(path)
    return {key: tuple(value.shape) for key, value in packed.items()}


def collection_identity(args, selected):
    settings = {name: value for name, value in vars(args).items()
                if name not in ("resume", "device", "output")}
    checkpoint = Path(args.checkpoint).resolve(strict=True)
    stat = checkpoint.stat()
    settings["checkpoint"] = [str(checkpoint), stat.st_size, stat.st_mtime_ns]
    settings["sample_indices"] = list(selected)
    return settings


def resume_shards(output, rank, selected, *, resume, identity):
    """Recover successes by dataset index, including prior episode IDs."""
    shards = sorted(output.glob(f"shard_r{rank}_*.pt"))
    run_file = output / f"collect_rank{rank}.json"
    if run_file.exists():
        if not resume:
            raise FileExistsError(f"{run_file} exists. Use --resume or a fresh output directory.")
        if json.loads(run_file.read_text()) != identity:
            raise ValueError(f"Collection arguments differ from {run_file}")
    elif shards:
        raise ValueError("Existing Oracle shards have no resume metadata. Use a fresh output directory.")
    else:
        write_json(run_file, identity)

    completed = set()
    episodes = []
    for index, path in enumerate(shards, start=1):
        if path.name != f"shard_r{rank}_{index:05d}.pt":
            raise ValueError(f"Discontinuous Oracle shards for rank {rank}: {path}")
        shard = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if "sample_index" not in shard:
            raise ValueError(f"Missing source indices in {path}. Use a fresh output directory.")
        indices = shard["sample_index"].reshape(-1).tolist()
        if len(indices) != len(set(indices)) or completed.intersection(indices):
            raise ValueError(f"Duplicate sample indices in {path}")
        if len(indices) != len(shard["episode_id"]):
            raise ValueError(f"Sample and episode counts differ in {path}")
        completed.update(indices)
        episodes.append(shard["episode_id"])
    if completed.difference(selected):
        raise ValueError("Saved Oracle indices are outside the current selection")
    return shards, [index for index in selected if index not in completed], episodes, len(completed)


def split_episodes(episode_ids, seed, holdout_frac=0.1):
    unique = sorted(set(int(x) for x in episode_ids.tolist()))
    rng = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(len(unique), generator=rng).tolist()
    holdout_n = max(1, int(round(len(unique) * holdout_frac))) if len(unique) > 1 else 0
    holdout = {unique[i] for i in order[:holdout_n]}
    train = {unique[i] for i in order[holdout_n:]}
    if train & holdout:
        raise RuntimeError("Episode leak between train and holdout")
    return train, holdout


def write_split(path, train, holdout, extra):
    payload = {
        "train_episode_ids": sorted(train),
        "holdout_episode_ids": sorted(holdout),
        **extra,
    }
    write_json(path, payload)


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def summarize_losses(path):
    data = torch.load(path, map_location="cpu", weights_only=False)
    stats = beta_from_improvements(data["losses"].float())
    return stats

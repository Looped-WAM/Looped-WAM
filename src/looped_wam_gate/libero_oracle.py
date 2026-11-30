"""LIBERO All-Depth Oracle for a frozen EEF10 policy."""
from __future__ import annotations


import numpy as np
import torch

from looped_wam_gate.collect import per_sample_action_loss
from looped_wam_gate.loop_runner import run_coda, run_core, run_prelude
from looped_wam_gate.oracle import beta_from_improvements


def to_eef10_sample(sample, normalizer, text_by_prompt):
    from looped_wam.backends.libero_plus.loopwam.libero_io import native7_to_eef10, state8_to_state10

    action = np.asarray(sample["action"].cpu().numpy(), dtype=np.float32)
    proprio = np.asarray(sample["proprio"].cpu().numpy(), dtype=np.float32).reshape(-1)
    action10 = normalizer.normalize(native7_to_eef10(action))
    state10 = normalizer.normalize(state8_to_state10(proprio), state=True)
    instruction = sample["instruction"]
    if isinstance(instruction, (list, tuple)):
        instruction = instruction[0]
    if instruction not in text_by_prompt:
        raise KeyError(f"Prompt missing from LIBERO text cache: {instruction!r}")
    context, context_mask = text_by_prompt[instruction]
    return {
        "video": sample["video"],
        "action": torch.from_numpy(np.asarray(action10, dtype=np.float32)),
        "proprio": torch.from_numpy(np.asarray(state10, dtype=np.float32)).view(1, 10),
        "action_is_pad": sample["action_is_pad"],
        "image_is_pad": sample["image_is_pad"],
        "context": context,
        "context_mask": context_mask,
        "episode_id": sample["episode_id"],
        "task_id": sample["task_id"],
        "instruction": instruction,
    }


def _payload_and_tokens(model, sample):
    """Like RoboTwin collect, without 3-cam geometry (LIBERO is 2-cam 224x448)."""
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
    # LIBERO MoT requires a real joint attention mask; it has no first_frame_tokens kwarg.
    mask = model._build_mot_attention_mask(
        (noisy_video.shape[-3] // model.video_expert.patch_size[0]) * tpf,
        noisy_action.shape[1], tpf, noisy_video.device)
    split_attention = False
    video, t_video, t_mod_video, context_video, context_mask_video, freqs_video, f_video, h_video, w_video, _ = model.video_expert.prepare(
        x=noisy_video, timestep=timestep_video, context=inp["context"],
        context_mask=inp["context_mask"], action=action,
        fuse_vae_embedding_in_latents=inp["fuse_vae_embedding_in_latents"])
    if hasattr(model, "add_geometry"):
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
def collect_libero_batch(model, sample, action_tokens=32):
    """Collect four action exits following the loaded policy’s recurrence."""
    model.eval()
    packed = _payload_and_tokens(model, sample)
    video, action, payload = packed["video"], packed["action"], packed["payload"]
    video, action = run_prelude(model.mot, video, action, payload)
    legacy = getattr(model.mot, "injections", None)
    if legacy is not None:
        inject_v, inject_a = legacy["video"](video), legacy["action"](action)
    hiddens, losses = [], []
    for loop in (1, 2, 3, 4):
        if legacy is not None and loop > 1:
            video = video + inject_v
            action = action + inject_a
        video, action = run_core(model.mot, video, action, payload)
        hiddens.append(action[:, :action_tokens].detach())
        coda_v, coda_a = run_coda(model.mot, video, action, payload)
        pred_video = model.video_expert.post(
            coda_v, packed["t_video"], packed["f_video"], packed["h_video"], packed["w_video"])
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


def summarize_loss_tensor(losses):
    return beta_from_improvements(losses.float())

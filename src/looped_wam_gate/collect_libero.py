#!/usr/bin/env python3
"""Collect LIBERO Oracle targets for all loop exits."""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from looped_wam_gate.collect import collection_identity, resume_shards, save_shard, split_episodes, write_split
from looped_wam_gate.libero_oracle import collect_libero_batch, summarize_loss_tensor, to_eef10_sample
from looped_wam_gate.libero_v3 import LiberoV3Dataset


def collate(batch):
    out = {}
    for key in batch[0]:
        values = [row[key] for row in batch]
        out[key] = values if isinstance(values[0], str) else torch.stack(values, 0)
    return out


def load_text_cache(contract):
    return {prompt: contract.text(prompt) for prompt in contract.prompts}


def encode_video(model, video):
    video = video.to(device=model.device, dtype=model.torch_dtype, non_blocking=True)
    if video.ndim != 5:
        raise ValueError(f"video must be [B,C,T,H,W], got {tuple(video.shape)}")
    encoded = model.vae.model.encode(video, model.vae.scale).clone()
    return encoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = all windows")
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--holdout-frac", type=float, default=0.1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.world_size < 1 or not (0 <= args.rank < args.world_size):
        raise SystemExit("Invalid rank/world-size")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / f"collect.rank{args.rank}.log"

    def log(msg):
        line = msg if isinstance(msg, str) else json.dumps(msg)
        print(line, flush=True)
        with log_path.open("a") as handle:
            handle.write(line + "\n")

    from looped_wam.backends.libero_plus.loopwam.inference import load_frozen_vae, load_loop_model
    from looped_wam.backends.libero_plus.loopwam.inference_contract import CacheContract

    log({"event": "load_dataset", "rank": args.rank, "world_size": args.world_size})
    dataset = LiberoV3Dataset(args.dataset_root, stats_json=None, stride=args.stride, normalize=False)
    rng = torch.Generator().manual_seed(args.seed)
    count = len(dataset) if not args.max_samples else min(int(args.max_samples), len(dataset))
    perm = torch.randperm(len(dataset), generator=rng)[:count].tolist()
    skip = min(max(int(args.skip), 0), len(perm))
    perm = perm[skip:][args.rank::args.world_size]
    shards, perm, episode_ids, done = resume_shards(
        output, args.rank, perm, resume=args.resume, identity=collection_identity(args, perm))
    log({"event": "dataset", "windows": len(dataset), "selected_total": count,
         "skip": skip, "resume_done": done, "rank_share": len(perm) + done,
         "rank_remaining": len(perm), "stride": args.stride})

    log({"event": "load_contract"})
    contract = CacheContract(args.cache_root)
    text_by_prompt = load_text_cache(contract)
    log({"event": "text_cache", "n": len(text_by_prompt)})

    log({"event": "load_model", "device": args.device})
    try:
        vae = load_frozen_vae(contract, args.device)
        log({"event": "vae", "source": "cache_contract"})
    except Exception as exc:
        log({"event": "vae_contract_failed", "error": f"{type(exc).__name__}: {exc}"})
        from safetensors.torch import load_file
        from looped_wam.wan.models.wan22.wan_video_vae import WanVideoVAE38
        vae = WanVideoVAE38()
        vae.load_state_dict(load_file(str(contract.vae_path)), assign=True, strict=True)
        vae = vae.to(device=args.device, dtype=torch.bfloat16).eval().requires_grad_(False)
        log({"event": "vae", "source": "safetensors_fallback"})
    model, step = load_loop_model(args.checkpoint, device=args.device, vae=vae)
    model.eval().requires_grad_(False)
    model.split_training_attention = False
    log({"event": "model_ready", "checkpoint_step": step,
         "loop_config": dict(getattr(model, "loop_config", {}) or {}),
         "proprio_dim": int(model.proprio_dim)})

    loader = DataLoader(Subset(dataset, perm), batch_size=1, shuffle=False, collate_fn=collate, num_workers=0)
    buffer = []
    shard_id = len(shards)
    n_ok = done
    n_err = 0
    amp = str(args.device).startswith("cuda")
    running = []
    for i, batch in enumerate(loader, 1):
        try:
            raw = {}
            for key, value in batch.items():
                if key in ("instruction", "prompt"):
                    raw[key] = value[0]
                elif torch.is_tensor(value) and value.shape[:1] == (1,):
                    raw[key] = value[0]
                else:
                    raw[key] = value
            packed = to_eef10_sample(raw, contract.normalizer, text_by_prompt)
            video = packed.pop("video")
            if video.ndim == 4:
                video = video.unsqueeze(0)
            packed["encoded_latents"] = encode_video(model, video)
            packed["action"] = packed["action"].unsqueeze(0)
            packed["proprio"] = packed["proprio"].unsqueeze(0)
            packed["action_is_pad"] = packed["action_is_pad"].unsqueeze(0)
            packed["image_is_pad"] = packed["image_is_pad"].unsqueeze(0)
            packed["context"] = packed["context"].unsqueeze(0)
            packed["context_mask"] = packed["context_mask"].unsqueeze(0)
            packed["episode_id"] = packed["episode_id"].reshape(-1)
            packed["task_id"] = packed["task_id"].reshape(-1)
            sample_index = perm[i - 1]
            torch.manual_seed(args.seed + sample_index)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                record = collect_libero_batch(model, packed)
            record["sample_index"] = torch.tensor([sample_index])
        except Exception as exc:
            n_err += 1
            log({"event": "sample_error", "i": i, "error": f"{type(exc).__name__}: {exc}",
                 "trace": traceback.format_exc()[-800:]})
            if n_err >= 8 and n_ok == done:
                raise
            continue
        n_ok += 1
        buffer.append(record)
        episode_ids.append(record["episode_id"])
        running.append(record["losses"])
        n = sum(row["losses"].shape[0] for row in buffer)
        if n_ok <= 5 or n_ok % 50 == 0:
            stats = summarize_loss_tensor(torch.cat(running, 0))
            log({"event": "sample", "i": i, "n_ok": n_ok, "n_err": n_err, "n_buffer": n,
                 "episode": int(record["episode_id"][0]),
                 "losses": [float(x) for x in record["losses"][0]],
                 "mean_loss": stats.get("mean_loss"),
                 "frac_improved": stats.get("frac_improved"),
                 "median_beta_critical": stats.get("median_beta_critical")})
        if n >= args.shard_size:
            shard_id += 1
            path = output / f"shard_r{args.rank}_{shard_id:05d}.pt"
            save_shard(buffer, path)
            shards.append(path)
            buffer = []
            log({"event": "shard", "path": str(path), "n_ok": n_ok, "n_err": n_err})
    if buffer:
        shard_id += 1
        path = output / f"shard_r{args.rank}_{shard_id:05d}.pt"
        save_shard(buffer, path)
        shards.append(path)
        log({"event": "shard", "path": str(path), "n_ok": n_ok, "n_err": n_err})
    episodes = torch.cat(episode_ids) if episode_ids else torch.zeros(0, dtype=torch.long)
    train, holdout = split_episodes(episodes, args.seed, args.holdout_frac)
    loss_stats = summarize_loss_tensor(torch.cat(running, 0)) if running else {}
    extra = {
        "checkpoint": args.checkpoint, "checkpoint_step": step,
        "n_states": int(n_ok), "shards": [str(p) for p in shards],
        "max_samples": count, "skip": skip, "stride": args.stride,
        "rank": args.rank, "world_size": args.world_size, "n_ok": n_ok, "n_err": n_err,
        "resume_done": done, "dataset_root": args.dataset_root,
        "cache_root": args.cache_root, "loss_stats": loss_stats,
        "action_dim": 10, "proprio_dim": 10, "representation": "native_delta_eef10",
    }
    write_split(output / f"split_rank{args.rank}.json", train, holdout, extra)
    (output / f"oracle_stats_rank{args.rank}.json").write_text(json.dumps(loss_stats, indent=2) + "\n")
    log({"event": "done", "shards": len(shards), "states": int(n_ok),
         "n_ok": n_ok, "n_err": n_err, "loss_stats": loss_stats})
    if n_ok <= 0:
        raise SystemExit("No Oracle samples were collected")


if __name__ == "__main__":
    main()

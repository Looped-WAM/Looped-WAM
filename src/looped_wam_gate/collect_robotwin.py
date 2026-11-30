#!/usr/bin/env python3
"""Collect RoboTwin Oracle targets for all loop exits."""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from looped_wam_gate.collect import collect_batch, collection_identity, resume_shards, save_shard, split_episodes, write_split


def collate(batch):
    out = {}
    for key in batch[0]:
        values = [row[key] for row in batch]
        out[key] = values if isinstance(values[0], str) else torch.stack(values, 0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--dataset-stats", required=True)
    parser.add_argument("--vae", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--tokenizer", default="google/umt5-xxl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-samples", type=int, default=512)
    parser.add_argument("--skip", type=int, default=0, help="Skip the first N indices of the seeded perm (already collected).")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--holdout-frac", type=float, default=0.1)
    parser.add_argument("--resume", action="store_true", help="Skip samples already written in this rank's shards.")
    parser.add_argument("--block-start", type=int, default=-1, help="If >=0, take contiguous perm[block_start:block_start+block_size] instead of rank stride.")
    parser.add_argument("--block-size", type=int, default=0, help="Samples for contiguous block mode (0 = to end of pool).")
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

    from looped_wam.backends.robotwin.loopwam.cache import install_cached_inputs
    from looped_wam.backends.robotwin.loopwam.robotwin_inference import load_policy
    from looped_wam.backends.robotwin.loopwam.robotwin_inputs import RoboTwinEncoders
    from looped_wam_gate.robotwin_v3 import RoboTwinV3Dataset

    log({"event": "load_dataset", "rank": args.rank, "world_size": args.world_size})
    dataset = RoboTwinV3Dataset(args.dataset_root, args.dataset_stats, stride=args.stride)
    rng = torch.Generator().manual_seed(args.seed)
    count = min(int(args.max_samples), len(dataset)) if args.max_samples else len(dataset)
    perm = torch.randperm(len(dataset), generator=rng)[:count].tolist()
    skip = min(max(int(args.skip), 0), len(perm))
    if args.block_start >= 0:
        bsize = args.block_size if args.block_size > 0 else (len(perm) - args.block_start)
        perm = perm[args.block_start:args.block_start + bsize]
    else:
        perm = perm[skip:][args.rank::args.world_size]
    shards, perm, episode_ids, done = resume_shards(
        output, args.rank, perm, resume=args.resume, identity=collection_identity(args, perm))
    log({"event": "dataset", "windows": len(dataset), "selected_total": count,
         "skip": skip, "resume_done": done, "rank_share": len(perm) + done,
         "rank_remaining": len(perm), "stride": args.stride})

    log({"event": "load_model", "device": args.device})
    encoders = RoboTwinEncoders(args.vae, args.text, args.tokenizer, args.device, vae_batch=1)
    model, step = load_policy(args.checkpoint, encoders.vae, args.device)
    install_cached_inputs(model)
    model.eval().requires_grad_(False)
    model.split_training_attention = True
    log({"event": "model_ready", "checkpoint_step": step})

    loader = DataLoader(Subset(dataset, perm), batch_size=1, shuffle=False, collate_fn=collate, num_workers=0)
    buffer = []
    shard_id = len(shards)
    n_ok = done
    n_err = 0
    amp = str(args.device).startswith("cuda")
    for i, batch in enumerate(loader, 1):
        try:
            encoded = encoders({
                "video": batch["video"],
                "prompt": batch["prompt"],
                "proprio": batch["proprio"],
                "action": batch["action"],
                "action_is_pad": batch["action_is_pad"],
                "image_is_pad": batch["image_is_pad"],
            })
            encoded["episode_id"] = batch["episode_id"].reshape(-1)
            encoded["task_id"] = batch["task_id"].reshape(-1)
            sample_index = perm[i - 1]
            torch.manual_seed(args.seed + sample_index)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                record = collect_batch(model, encoded)
            record["sample_index"] = torch.tensor([sample_index])
        except Exception as exc:
            n_err += 1
            log({"event": "sample_error", "i": i, "error": f"{type(exc).__name__}: {exc}",
                 "trace": traceback.format_exc()[-500:]})
            continue
        n_ok += 1
        buffer.append(record)
        episode_ids.append(record["episode_id"])
        n = sum(row["losses"].shape[0] for row in buffer)
        if n_ok <= 5 or n_ok % 50 == 0:
            log({"event": "sample", "i": i, "n_ok": n_ok, "n_err": n_err, "n_buffer": n,
                 "episode": int(record["episode_id"][0]),
                 "losses": [float(x) for x in record["losses"][0]]})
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
    write_split(output / f"split_rank{args.rank}.json", train, holdout, {
        "checkpoint": args.checkpoint, "checkpoint_step": step,
        "n_states": int(n_ok), "shards": [str(p) for p in shards],
        "max_samples": count, "skip": skip, "stride": args.stride,
        "rank": args.rank, "world_size": args.world_size, "n_ok": n_ok, "n_err": n_err,
        "resume_done": done,
    })
    log({"event": "done", "shards": len(shards), "states": int(n_ok),
         "n_ok": n_ok, "n_err": n_err})


if __name__ == "__main__":
    main()

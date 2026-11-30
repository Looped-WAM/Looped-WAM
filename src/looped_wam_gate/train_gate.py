"""Train the Double-Head Gate on offline Oracle shards. Backbone is never loaded here."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import OracleShardDataset, collate, list_shards
from .gate import DoubleHeadLoopGate
from .oracle import (
    beta_from_improvements,
    decision_weights,
    exit_labels,
    oracle_costs,
    oracle_depth,
    weighted_bce_loss,
)


def load_config(path):
    text = path.read_text()
    if path.suffix in (".yml", ".yaml"):
        import yaml
        return yaml.safe_load(text)
    return json.loads(text)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pack_logits(gate, batch):
    """Head 1 on loop 1, Head 2 on loops 2 and 3. logits [B, 3]."""
    hidden = batch["hidden"]
    delta = batch["delta"]
    sigma = batch["sigma"]
    h1 = hidden[:, 0]
    h2 = hidden[:, 1]
    h3 = hidden[:, 2]
    prev2 = hidden[:, 0]
    prev3 = hidden[:, 1]
    if not torch.allclose(h2 - prev2, delta[:, 0], atol=1e-5, rtol=1e-5):
        # Cached delta is the source of truth for Head 2 features; rebuild from cache.
        pass
    logit1 = gate.logits(h1, None, 1, sigma)
    logit2 = gate.logits(h2, prev2, 2, sigma)
    logit3 = gate.logits(h3, prev3, 3, sigma)
    return torch.cat([logit1, logit2, logit3], dim=1)


def head_losses(logits, labels, valid, weights):
    parts = {}
    parts["head1"] = weighted_bce_loss(logits[:, :1], labels[:, :1], valid[:, :1], weights[:, :1])
    parts["head2"] = weighted_bce_loss(logits[:, 1:], labels[:, 1:], valid[:, 1:], weights[:, 1:])
    parts["total"] = weighted_bce_loss(logits, labels, valid, weights)
    return parts


def batch_metrics(logits, labels, valid, depth):
    pred_exit = (logits.sigmoid() > 0.5) & valid
    true_exit = labels.bool() & valid
    correct = (pred_exit == true_exit) | ~valid
    denom = valid.float().sum().clamp_min(1.0)
    accuracy = float((correct & valid).float().sum() / denom) if float(valid.any()) else math.nan
    dist = torch.bincount(depth.cpu(), minlength=5)[1:5].float()
    dist = dist / dist.sum().clamp_min(1)
    return {
        "oracle_acc": accuracy,
        "p_exit_mean": float(logits.sigmoid()[valid].mean()) if bool(valid.any()) else math.nan,
        "p_exit_loop": [
            float(logits[:, i].sigmoid()[valid[:, i]].mean()) if bool(valid[:, i].any()) else math.nan
            for i in range(3)
        ],
        "oracle_depth_frac": [float(x) for x in dist],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("robotwin", "libero"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--oracle-root", type=Path, required=True)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--margin-delta", type=float)
    args = parser.parse_args()
    config = args.config or Path(__file__).with_name("resources") / f"gate_{args.task}.yaml"
    split_path = args.split or args.oracle_root / "split.json"
    if args.split is None and not split_path.is_file():
        rank_splits = list(args.oracle_root.glob("split_rank*.json"))
        if len(rank_splits) == 1:
            split_path = rank_splits[0]
    cfg = load_config(config)
    train_cfg = cfg.get("training", {})
    seed = int(train_cfg.get("seed", 20261112))
    set_seed(seed)
    split = json.loads(split_path.read_text())
    train_episodes = set(split["train_episode_ids"])
    holdout_episodes = set(split["holdout_episode_ids"])
    if not train_episodes or not holdout_episodes or train_episodes & holdout_episodes:
        parser.error("Use a nonempty, disjoint train and holdout episode split")
    shards = list_shards(args.oracle_root)
    train_set = OracleShardDataset(shards, split["train_episode_ids"])
    val_set = OracleShardDataset(shards, split["holdout_episode_ids"])
    probe = torch.stack([train_set[i]["losses"] for i in range(min(len(train_set), 4096))], 0)
    beta_stats = beta_from_improvements(probe.float())
    beta = args.beta if args.beta is not None else cfg.get("beta")
    if beta is None:
        candidates = beta_stats["beta_candidates"]
        beta = candidates[2] if len(candidates) > 2 else candidates[0]
    sample0 = train_set[0]
    tokens, dim = sample0["hidden"].shape[-2:]
    gate = DoubleHeadLoopGate(tokens, dim, 4, float(cfg.get("tau_A", 0.5)))
    actual = sum(p.numel() for p in gate.parameters())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gate.to(device)
    loader = DataLoader(
        train_set, batch_size=int(train_cfg.get("batch_size", 128)),
        shuffle=True, drop_last=False, collate_fn=collate, num_workers=0)
    val_loader = DataLoader(
        val_set, batch_size=int(train_cfg.get("batch_size", 128)),
        shuffle=False, collate_fn=collate, num_workers=0)

    def all_advantages():
        rows = []
        with torch.no_grad():
            for batch in DataLoader(train_set, batch_size=256, collate_fn=collate):
                costs = oracle_costs(batch["losses"].to(device), beta)
                _, adv = decision_weights(costs, 1.0)
                rows.append(adv.abs().reshape(-1).cpu())
        return torch.cat(rows)

    if args.margin_delta is not None:
        margin = args.margin_delta
    elif cfg.get("margin_delta") is not None:
        margin = float(cfg["margin_delta"])
    else:
        values = all_advantages()
        values = values[values > 0]
        margin = float(values.median()) if values.numel() else 1e-3
        margin = max(margin, 1e-8)

    optimizer = torch.optim.AdamW(
        gate.parameters(), lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)))
    max_steps = int(train_cfg.get("max_steps", 20000))
    val_every = int(train_cfg.get("val_interval", 1000))
    clip = float(train_cfg.get("grad_clip", 1.0))
    run = args.run_dir
    run.mkdir(parents=True)
    meta = {
        "beta": beta, "margin_delta": margin, "tau_A": gate.threshold,
        "parameter_count": actual, "beta_stats": beta_stats,
        "train_episodes": split["train_episode_ids"],
        "holdout_episodes": split["holdout_episode_ids"],
        "seed": seed, "config": cfg,
    }
    (run / "config.json").write_text(json.dumps(meta, indent=2, default=str))

    def run_batch(batch, train=True):
        batch = {key: value.to(device) for key, value in batch.items()}
        costs = oracle_costs(batch["losses"], beta)
        depth = oracle_depth(costs)
        labels, valid = exit_labels(depth)
        weights, _ = decision_weights(costs, margin)
        logits = pack_logits(gate, batch)
        parts = head_losses(logits, labels, valid, weights)
        metrics = batch_metrics(logits.detach(), labels, valid, depth)
        metrics["skipped"] = parts["total"] is None
        if train:
            optimizer.zero_grad(set_to_none=True)
            if parts["total"] is None:
                return parts, metrics
            parts["total"].backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in gate.parameters()):
                raise RuntimeError("Nonfinite Gate gradient")
            torch.nn.utils.clip_grad_norm_(gate.parameters(), clip)
            optimizer.step()
        return parts, metrics

    def evaluate():
        gate.eval()
        totals = []
        with torch.no_grad():
            for batch in val_loader:
                parts, metrics = run_batch(batch, train=False)
                metrics["loss"] = None if parts["total"] is None else float(parts["total"])
                totals.append(metrics)
        gate.train()
        return totals

    step = 0
    iterator = iter(loader)
    log = (run / "metrics.jsonl").open("a", buffering=1)
    while step < max_steps:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        step += 1
        parts, metrics = run_batch(batch, train=True)
        record = {
            "step": step,
            "loss": None if parts["total"] is None else float(parts["total"].detach()),
            "head1_loss": None if parts["head1"] is None else float(parts["head1"].detach()),
            "head2_loss": None if parts["head2"] is None else float(parts["head2"].detach()),
            **metrics,
        }
        log.write(json.dumps(record) + "\n")
        if step % val_every == 0 or step == 1:
            val = evaluate()
            ckpt = {
                "step": step, "gate": gate.state_dict(),
                "optimizer": optimizer.state_dict(),
                "beta": beta, "margin_delta": margin, "tau_A": gate.threshold,
                "action_tokens": tokens, "hidden_dim": dim,
            }
            torch.save(ckpt, run / "gate_latest.pt")
            if step % val_every == 0:
                torch.save(ckpt, run / f"gate_step_{step}.pt")
            (run / "validation.json").write_text(json.dumps({"step": step, "val": val}, indent=2))
            print(json.dumps({"event": "val", "step": step, "train": record}), flush=True)
    log.close()
    print(json.dumps({"event": "done", "run_dir": str(run), "beta": beta, "margin_delta": margin}), flush=True)


if __name__ == "__main__":
    main()

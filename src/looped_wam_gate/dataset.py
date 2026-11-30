"""Offline Oracle shards. Train/holdout isolation is by episode_id."""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset


class OracleShardDataset(Dataset):
    def __init__(self, shards, episode_ids=None, expand_loops=True):
        rows = []
        allowed = None if episode_ids is None else {int(x) for x in episode_ids}
        for shard in shards:
            payload = torch.load(shard, map_location="cpu", weights_only=False)
            n = payload["losses"].shape[0]
            for index in range(n):
                episode = int(payload["episode_id"][index])
                if allowed is not None and episode not in allowed:
                    continue
                rows.append((payload, index))
        if not rows:
            raise ValueError("Oracle dataset is empty after episode filtering")
        self.rows = rows
        self.expand_loops = expand_loops

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        payload, row = self.rows[index]
        hidden = payload["action_hidden"][row]  # [3, T, D] loops 1..3
        delta = payload["action_delta"][row]    # [2, T, D] loops 2..3
        item = {
            "hidden": hidden,
            "delta": delta,
            "losses": payload["losses"][row],
            "sigma": payload["sigma"][row],
            "episode_id": payload["episode_id"][row],
            "task_id": payload["task_id"][row],
            "timestep": payload["timestep"][row],
        }
        return item


def collate(batch):
    keys = batch[0].keys()
    return {key: torch.stack([row[key] for row in batch], dim=0) for key in keys}


def list_shards(root):
    root = Path(root)
    shards = sorted(root.glob("shard_*.pt"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.pt under {root}")
    return shards

"""Read normalization statistics from LeRobot and published RoboTwin assets."""
import json

import numpy as np
import torch


def read_jsonl(path):
    with path.open() as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def episode_moments(path, feature):
    total = 0.0
    mean = 0.0
    squared_deviation = 0.0
    for row in read_jsonl(path):
        stats = row["stats"][feature]
        count = float(np.asarray(stats["count"]).reshape(-1)[0])
        if count <= 0:
            continue
        center = np.asarray(stats["mean"], dtype=np.float64)
        variance = np.square(np.asarray(stats["std"], dtype=np.float64))
        shift = center - mean
        squared_deviation += variance * count + np.square(shift) * total * count / (total + count)
        mean = mean + shift * count / (total + count)
        total += count
    if not total:
        raise ValueError(f"No usable episode statistics for {feature}")
    return mean, np.sqrt(squared_deviation / total)



def robotwin_moments(path):
    native_episode_stats = path.suffix == ".jsonl"
    stats = None if native_episode_stats else json.loads(path.read_text())
    result = {}
    for key, feature in (("action", "action"), ("state", "observation.state")):
        if native_episode_stats:
            mean, std = episode_moments(path, feature)
        else:
            source = stats.get(feature, stats.get(key))
            if not isinstance(source, dict):
                raise ValueError(f"Missing statistics for {feature}")
            field = source.get("default", source)
            mean = field.get("mean", field.get("global_mean"))
            std = field.get("std", field.get("global_std"))
        mean = torch.as_tensor(np.asarray(mean, dtype=np.float32).reshape(-1))
        std = torch.as_tensor(np.asarray(std, dtype=np.float32).reshape(-1))
        if (mean.shape != (14,) or std.shape != (14,) or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or (std < 0).any()):
            raise ValueError(f"Expected 14-D finite mean/std for {feature}")
        result[key] = (mean, std)
    return result

"""Local assets and checkpoint paths for LIBERO inference."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from .libero_io import EEFNormalizer

DEFAULT_CACHE = os.getenv("LOOPWAM_LIBERO_ASSETS", "assets/libero_inference_assets")
DEFAULT_RUN = os.getenv("LOOPWAM_LIBERO_RUN", "runs/libero")


class CacheContract:
    def __init__(self, root=DEFAULT_CACHE):
        self.root = Path(root)
        stats = self.root / "source_metadata/libero_normalization_stats.npy"
        self.normalizer = EEFNormalizer(np.load(stats, allow_pickle=True).item())
        build = json.loads((self.root / "build_config.json").read_text())
        self.prompts = {item["prompt"]: item["text_key"] for item in build["prompts"]}
        self.vae_path = self.root / "assets/vae_bf16.safetensors"

    def text(self, prompt):
        key = self.prompts.get(prompt)
        if key is None:
            raise ValueError(f"Prompt is absent from the cached text embeddings: {prompt!r}")
        data = torch.load(self.root / "text" / f"{key}.pt", map_location="cpu", weights_only=True)
        if data["context"].shape != (128, 4096) or data["context_mask"].shape != (128,):
            raise ValueError("Expected 128 text tokens with width 4096")
        return data["context"], data["context_mask"].bool()


def resolve_checkpoint(run_dir=DEFAULT_RUN, checkpoint=None):
    if checkpoint is not None:
        path = Path(checkpoint)
        return (path / "policy.pt" if path.is_dir() else path).resolve(strict=True)
    run = Path(run_dir)
    pointer = run / "latest_checkpoint.json"
    shared = run / "checkpoints/latest_complete.json"
    if pointer.is_file():
        record = json.loads(pointer.read_text())
        local = Path(record["local"]) / "policy.pt"
        path = local if local.is_file() else Path(record["shared"]) / "policy.pt"
    elif shared.is_file():
        path = Path(json.loads(shared.read_text())["checkpoint"]) / "policy.pt"
    else:
        raise FileNotFoundError(f"No checkpoint found in {run}. Supply an explicit checkpoint path.")
    return path.resolve(strict=True)

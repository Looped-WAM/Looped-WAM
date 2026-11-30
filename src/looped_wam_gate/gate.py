"""Action-only Double-Head Linear Gate.

Head 1 (loop=1): flatten(H) + 1/N + sigma -> Linear(T*D+2, 1)
Head 2 (loop=2,3, shared): flatten(H) + flatten(H-H_prev) + r/N + sigma
    -> Linear(2*T*D+2, 1)
"""
from __future__ import annotations

import torch
from torch import nn


def gate_parameter_count(action_tokens: int, hidden_dim: int) -> int:
    head1 = (action_tokens * hidden_dim + 2) + 1
    head2 = (2 * action_tokens * hidden_dim + 2) + 1
    return head1 + head2


class DoubleHeadLoopGate(nn.Module):
    def __init__(self, action_tokens: int, hidden_dim: int, max_loops: int = 4, threshold: float = 0.5):
        super().__init__()
        if action_tokens < 1 or hidden_dim < 1:
            raise ValueError("action_tokens and hidden_dim must be positive")
        if max_loops != 4:
            raise ValueError("This gate is specified for N=4")
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.action_tokens = int(action_tokens)
        self.hidden_dim = int(hidden_dim)
        self.max_loops = int(max_loops)
        self.threshold = float(threshold)
        self.head1 = nn.Linear(action_tokens * hidden_dim + 2, 1, dtype=torch.float32)
        self.head2 = nn.Linear(2 * action_tokens * hidden_dim + 2, 1, dtype=torch.float32)
        nn.init.zeros_(self.head1.weight)
        nn.init.zeros_(self.head1.bias)
        nn.init.zeros_(self.head2.weight)
        nn.init.zeros_(self.head2.bias)

    def _check_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        if tuple(hidden.shape[1:]) != (self.action_tokens, self.hidden_dim):
            raise ValueError(
                f"Action hidden shape {tuple(hidden.shape)} != "
                f"[B, {self.action_tokens}, {self.hidden_dim}]"
            )
        if not torch.isfinite(hidden).all():
            raise FloatingPointError("Nonfinite action hidden state")
        return hidden.detach().float()

    def _sigma(self, hidden: torch.Tensor, sigma) -> torch.Tensor:
        batch = hidden.shape[0]
        value = torch.as_tensor(sigma, device=hidden.device, dtype=torch.float32).reshape(-1)
        if value.numel() == 1:
            value = value.expand(batch)
        if value.numel() != batch:
            raise ValueError("sigma must be scalar or per-sample")
        if not torch.isfinite(value).all():
            raise FloatingPointError("Nonfinite denoising sigma")
        return value

    def logits(self, hidden, previous, loop_index, sigma):
        """Return [B, 1] logits. loop_index is 1-based. Loop 4 is not gated."""
        loop_index = int(loop_index)
        if loop_index not in (1, 2, 3):
            raise ValueError("Gate runs only at loop 1, 2, or 3")
        h = self._check_hidden(hidden)
        batch = h.shape[0]
        progress = h.new_full((batch, 1), loop_index / self.max_loops)
        noise = self._sigma(h, sigma).unsqueeze(1)
        if loop_index == 1:
            if previous is not None:
                raise ValueError("Head 1 does not take a previous hidden state")
            features = torch.cat((h.flatten(1), progress, noise), dim=1)
            layer = self.head1
        else:
            if previous is None:
                raise ValueError("Head 2 requires the previous-loop action hidden state")
            prev = self._check_hidden(previous)
            if prev.shape != h.shape:
                raise ValueError("Hidden difference requires matching shapes")
            delta = h - prev
            features = torch.cat((h.flatten(1), delta.flatten(1), progress, noise), dim=1)
            layer = self.head2
        if not torch.isfinite(features).all():
            raise FloatingPointError("Nonfinite gate features")
        with torch.autocast(device_type=features.device.type, enabled=False):
            logits = layer(features)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite gate logits")
        return logits

    def forward(self, hidden, previous, loop_index, sigma):
        return torch.sigmoid(self.logits(hidden, previous, loop_index, sigma))

    def decide(self, hidden, previous, loop_index, sigma, threshold=None):
        tau = self.threshold if threshold is None else float(threshold)
        probability = self.forward(hidden, previous, loop_index, sigma)
        return probability, probability > tau

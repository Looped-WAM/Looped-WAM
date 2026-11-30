"""All-depth Oracle costs, labels, and weighted BCE. No backbone gradients."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def per_sample_action_loss(prediction, target, action_is_pad=None, weight=None, loss_lambda=1.0):
    """Match LoopWAM.training_loss action term, but keep shape [B].

    Original reduction:
      MSE(none) over action dim -> mean over tokens, optional pad mask,
      multiply Flow-Matching training_weight, then batch mean.
    Oracle compares depths before any batch mean.
    """
    if prediction.shape != target.shape:
        raise ValueError(f"prediction {tuple(prediction.shape)} != target {tuple(target.shape)}")
    token = F.mse_loss(prediction.float(), target.float(), reduction="none")
    if token.ndim != 3:
        raise ValueError(f"Action prediction must be [B, T, A], got {tuple(token.shape)}")
    token = token.mean(-1)
    if action_is_pad is not None:
        valid = (~action_is_pad.bool()).to(token.dtype)
        if valid.shape != token.shape:
            raise ValueError("action_is_pad must be [B, T]")
        token = (token * valid).sum(1) / valid.sum(1).clamp_min(1.0)
    else:
        token = token.mean(1)
    if weight is not None:
        scale = torch.as_tensor(weight, device=token.device, dtype=token.dtype).reshape(-1)
        if scale.numel() == 1:
            scale = scale.expand_as(token)
        if scale.shape != token.shape:
            raise ValueError("training_weight must be scalar or [B]")
        token = token * scale
    loss = token * float(loss_lambda)
    if not torch.isfinite(loss).all():
        raise FloatingPointError("Nonfinite per-sample action loss")
    return loss.detach()


def oracle_costs(losses, beta, max_loops=4):
    """Jr = Lr + beta * (r-1)/(N-1). losses is [B, N] for r=1..N."""
    if losses.ndim != 2 or losses.shape[-1] != max_loops:
        raise ValueError(f"losses must be [B, {max_loops}]")
    if not torch.isfinite(losses).all():
        raise FloatingPointError("Nonfinite oracle action losses")
    device, dtype = losses.device, losses.dtype
    progress = torch.arange(max_loops, device=device, dtype=dtype) / max(max_loops - 1, 1)
    return losses.detach() + float(beta) * progress


def oracle_depth(costs):
    """R* = argmin(J)+1. Ties keep the shallower loop (first min)."""
    if costs.ndim != 2:
        raise ValueError("costs must be [B, N]")
    return costs.argmin(dim=-1) + 1


def exit_labels(depth, max_loops=4):
    """Per-loop Exit=1 / Continue=0 labels and valid mask for loops 1..N-1.

    R*=1: Exit at 1, ignore 2/3
    R*=2: Continue, Exit, ignore
    R*=3: Continue, Continue, Exit
    R*=4: Continue, Continue, Continue
    """
    if (depth < 1).any() or (depth > max_loops).any():
        raise ValueError("Oracle depth must be in 1..N")
    loops = torch.arange(1, max_loops, device=depth.device).view(1, -1)
    star = depth.view(-1, 1)
    valid = loops <= star.clamp(max=max_loops - 1)
    labels = (loops == star).to(dtype=torch.float32)
    return labels, valid


def decision_weights(costs, margin_delta):
    """weight = min(1, |min(J_{r+1..N}) - J_r| / margin_delta) for r=1..N-1."""
    if margin_delta <= 0:
        raise ValueError("margin_delta must be > 0")
    if costs.ndim != 2 or costs.shape[-1] < 2:
        raise ValueError("costs must be [B, N] with N>=2")
    n = costs.shape[-1]
    continue_best = []
    for index in range(n - 1):
        continue_best.append(costs[:, index + 1 :].min(dim=-1).values)
    advantage = torch.stack(continue_best, dim=1) - costs[:, :-1]
    weight = (advantage.abs() / float(margin_delta)).clamp(max=1.0)
    return weight.detach(), advantage.detach()


def weighted_bce_loss(logits, labels, valid, weights, eps=1e-8):
    """L = sum(mask * w * BCE) / (sum(mask * w) + eps). Returns None if no mass."""
    if logits.shape != labels.shape or logits.shape != valid.shape or logits.shape != weights.shape:
        raise ValueError("logits/labels/valid/weights must share shape")
    bce = F.binary_cross_entropy_with_logits(logits.float(), labels.float(), reduction="none")
    mask = valid.to(dtype=bce.dtype)
    mass = (mask * weights.float()).detach()
    total = mass.sum()
    if float(total) <= 0:
        return None
    loss = (mass * bce).sum() / (total + eps)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite gate BCE")
    return loss


def beta_from_improvements(losses):
    """losses [M, 4] -> median of 3*delta_L on positive adjacent improvements, plus candidates."""
    if losses.ndim != 2 or losses.shape[-1] != 4:
        raise ValueError("losses must be [M, 4]")
    delta = losses[:, :-1] - losses[:, 1:]
    positive = delta[delta > 0]
    stats = {
        "n_states": int(losses.shape[0]),
        "n_positive_improvements": int(positive.numel()),
        "mean_loss": [float(x) for x in losses.mean(0)],
        "mean_delta": [float(x) for x in delta.mean(0)],
        "frac_improved": [float((delta[:, i] > 0).float().mean()) for i in range(3)],
    }
    if positive.numel() == 0:
        stats["median_beta_critical"] = None
        stats["beta_candidates"] = [0.0]
        stats["warning"] = "No positive adjacent Action-Loss improvements; only beta=0 is defined."
        return stats
    critical = 3.0 * positive
    median = float(critical.median())
    stats["median_beta_critical"] = median
    stats["beta_candidates"] = [0.0, 0.1 * median, 0.3 * median, median, 3.0 * median]
    return stats

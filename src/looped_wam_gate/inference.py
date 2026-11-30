"""Per-NFE loop selection.

Default closed-loop path is video KV-cache + action early-exit
(`action_core_with_exits`). Joint Core (`joint_core_with_exits`) stays as ablation.
"""
from __future__ import annotations

import torch

from .gate import DoubleHeadLoopGate
from .loop_runner import (
    cache_loops_from_length,
    model_loop_layers,
    run_action_coda_kv,
    run_action_core_kv,
    run_action_prelude_kv,
    run_coda,
    run_core,
    run_prelude,
    video_plan_length,
)


def _slice_payload(payload, index, batch_size):
    selected = {}
    for key, value in payload.items():
        if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == batch_size:
            selected[key] = value.index_select(0, index)
        else:
            selected[key] = value
    return selected


def _hidden(action_tokens, action_tokens_count):
    if action_tokens.shape[1] < action_tokens_count:
        raise ValueError("Action sequence is shorter than the gate horizon")
    return action_tokens[:, :action_tokens_count]


@torch.no_grad()
def joint_core_with_exits(
    mot,
    video,
    action,
    payload,
    *,
    depths,
    action_tokens_count,
    gate=None,
    sigma=None,
    threshold=0.5,
    save_compute=True,
):
    """Run prelude + 1..4 cores + one coda.

    depths:
      None  -> Double-Head Gate (requires gate)
      int   -> same depth for every sample
      [B]   -> per-sample planned depth (fixed/random)
    Returns video, action, used_depth [B], mean_loops, used_compaction.
    """
    batch = video.shape[0]
    device = video.device
    if depths is None:
        if gate is None:
            raise ValueError("Adaptive mode requires a gate")
        planned = torch.full((batch,), 4, device=device, dtype=torch.long)
        adaptive = True
    else:
        planned = torch.as_tensor(depths, device=device, dtype=torch.long).reshape(-1)
        if planned.numel() == 1:
            planned = planned.expand(batch)
        if planned.numel() != batch or ((planned < 1) | (planned > 4)).any():
            raise ValueError("depths must be in 1..4 per sample")
        adaptive = False

    video, action = run_prelude(mot, video, action, payload)
    previous = None
    used = torch.ones(batch, device=device, dtype=torch.long)
    active = torch.ones(batch, device=device, dtype=torch.bool)
    compacted = False

    for loop in (1, 2, 3, 4):
        still = active if adaptive else (active & (planned >= loop))
        if not bool(still.any()):
            break
        index = still.nonzero(as_tuple=False).flatten()
        if save_compute and int(still.sum()) < batch:
            compacted = True
            v_run, a_run = video.index_select(0, index), action.index_select(0, index)
            payload_run = _slice_payload(payload, index, batch)
            v_run, a_run = run_core(mot, v_run, a_run, payload_run)
            video = video.index_copy(0, index, v_run.to(video.dtype))
            action = action.index_copy(0, index, a_run.to(action.dtype))
            hidden = _hidden(a_run, action_tokens_count)
            prev_sel = None if previous is None else previous.index_select(0, index)
            sigma_sel = sigma
            if torch.is_tensor(sigma) and torch.as_tensor(sigma).reshape(-1).numel() == batch:
                sigma_sel = torch.as_tensor(sigma, device=device).reshape(-1).index_select(0, index)
        else:
            if int(still.sum()) < batch:
                compacted = False
            frozen_v, frozen_a = video, action
            video, action = run_core(mot, video, action, payload)
            if int(still.sum()) < batch:
                keep = still.view(-1, *([1] * (video.ndim - 1)))
                video = torch.where(keep, video, frozen_v)
                keep_a = still.view(-1, *([1] * (action.ndim - 1)))
                action = torch.where(keep_a, action, frozen_a)
            hidden = _hidden(action, action_tokens_count)[still]
            prev_sel = None if previous is None else previous[still]
            sigma_sel = sigma
            if torch.is_tensor(sigma) and torch.as_tensor(sigma).reshape(-1).numel() == batch:
                sigma_sel = torch.as_tensor(sigma, device=device).reshape(-1).index_select(0, index)

        used[still] = loop
        if loop == 4:
            break
        if adaptive:
            _, should_exit = gate.decide(
                hidden, prev_sel, loop, sigma_sel, threshold=threshold)
            should_exit = should_exit.reshape(-1)
            keep_index = index[~should_exit]
            active.fill_(False)
            active[keep_index] = True
        else:
            active = still & (planned > loop)
        previous = action[:, :action_tokens_count].detach()

    video, action = run_coda(mot, video, action, payload)
    return {
        "video": video,
        "action": action,
        "used_depth": used,
        "mean_loops": float(used.float().mean()),
        "saved_core_compute": compacted,
    }


def _slice_kv_batch(video_k, video_v, index, batch_size):
    def take(xs):
        out = []
        for item in xs:
            if torch.is_tensor(item) and item.dim() > 0 and item.shape[0] == batch_size:
                out.append(item.index_select(0, index))
            else:
                out.append(item)
        return out
    return take(video_k), take(video_v)


@torch.no_grad()
def action_core_with_exits(
    mot,
    action,
    payload,
    video_k,
    video_v,
    *,
    depths,
    action_tokens_count,
    gate=None,
    sigma=None,
    threshold=0.5,
    save_compute=True,
    cache_loops=None,
):
    """Action-only prelude + 1..4 cores + coda, attending a frozen video KV cache.

    Video must have been prefilled with `cache_loops` (default: inferred from cache
    length). Coda attends the prefilled video coda, which is after cache_loops cores.
    """
    if len(video_k) != len(video_v):
        raise ValueError("video K/V cache length mismatch")
    layers = model_loop_layers(mot)
    if cache_loops is None:
        cache_loops = cache_loops_from_length(len(video_k), layers)
    if len(video_k) != video_plan_length(cache_loops, layers):
        raise ValueError(
            f"video KV length {len(video_k)} != plan for cache_loops={cache_loops}")

    batch = action.shape[0]
    device = action.device
    if depths is None:
        if gate is None:
            raise ValueError("Adaptive mode requires a gate")
        planned = torch.full((batch,), cache_loops, device=device, dtype=torch.long)
        adaptive = True
        max_loop = cache_loops
    else:
        planned = torch.as_tensor(depths, device=device, dtype=torch.long).reshape(-1)
        if planned.numel() == 1:
            planned = planned.expand(batch)
        if planned.numel() != batch or ((planned < 1) | (planned > cache_loops)).any():
            raise ValueError(f"depths must be in 1..{cache_loops} per sample")
        adaptive = False
        max_loop = int(planned.max())

    action = run_action_prelude_kv(mot, action, payload, video_k, video_v)
    previous = None
    used = torch.ones(batch, device=device, dtype=torch.long)
    active = torch.ones(batch, device=device, dtype=torch.bool)
    compacted = False

    for loop in range(1, max_loop + 1):
        still = active if adaptive else (active & (planned >= loop))
        if not bool(still.any()):
            break
        index = still.nonzero(as_tuple=False).flatten()
        if save_compute and int(still.sum()) < batch:
            compacted = True
            a_run = action.index_select(0, index)
            payload_run = _slice_payload(payload, index, batch)
            k_run, v_run = _slice_kv_batch(video_k, video_v, index, batch)
            a_run = run_action_core_kv(mot, a_run, payload_run, k_run, v_run, loop)
            action = action.index_copy(0, index, a_run.to(action.dtype))
            hidden = _hidden(a_run, action_tokens_count)
            prev_sel = None if previous is None else previous.index_select(0, index)
            sigma_sel = sigma
            if torch.is_tensor(sigma) and torch.as_tensor(sigma).reshape(-1).numel() == batch:
                sigma_sel = torch.as_tensor(sigma, device=device).reshape(-1).index_select(0, index)
        else:
            frozen = action
            action = run_action_core_kv(mot, action, payload, video_k, video_v, loop)
            if int(still.sum()) < batch:
                keep = still.view(-1, *([1] * (action.ndim - 1)))
                action = torch.where(keep, action, frozen)
            hidden = _hidden(action, action_tokens_count)[still]
            prev_sel = None if previous is None else previous[still]
            sigma_sel = sigma
            if torch.is_tensor(sigma) and torch.as_tensor(sigma).reshape(-1).numel() == batch:
                sigma_sel = torch.as_tensor(sigma, device=device).reshape(-1).index_select(0, index)

        used[still] = loop
        if loop == cache_loops:
            break
        if adaptive:
            _, should_exit = gate.decide(
                hidden, prev_sel, loop, sigma_sel, threshold=threshold)
            should_exit = should_exit.reshape(-1)
            keep_index = index[~should_exit]
            active.fill_(False)
            active[keep_index] = True
        else:
            active = still & (planned > loop)
        previous = action[:, :action_tokens_count].detach()

    action = run_action_coda_kv(mot, action, payload, video_k, video_v, cache_loops)
    return {
        "action": action,
        "used_depth": used,
        "mean_loops": float(used.float().mean()),
        "saved_core_compute": compacted,
        "cache_loops": int(cache_loops),
    }


def depths_for_mode(mode, batch, device, cache_loops=4):
    if mode in ("adaptive", "gate"):
        return None
    if mode in ("fixed_1", "force_1"):
        return 1
    if mode in ("fixed_2", "force_2"):
        return 2
    if mode in ("fixed_3", "force_3"):
        return 3
    if mode in ("fixed_4", "force_4"):
        return 4
    if mode == "random":
        return torch.randint(1, cache_loops + 1, (batch,), device=device)
    raise ValueError(f"Unknown loop mode {mode!r}")


def video_prefill_loops_for_mode(mode, video_loops=4):
    """Constant-depth diagnostics prefill video at that depth so they match Fixed-r KV-cache."""
    if mode in ("fixed_1", "force_1"):
        return 1
    if mode in ("fixed_2", "force_2"):
        return 2
    if mode in ("fixed_3", "force_3"):
        return 3
    if mode in ("fixed_4", "force_4"):
        return 4
    return int(video_loops)


@torch.no_grad()
def denoise_action_kv_with_exits(
    model,
    latents_action,
    timestep_action,
    context,
    context_mask,
    video_cache_k,
    video_cache_v,
    action_attention_mask,
    *,
    mode="adaptive",
    gate=None,
    threshold=0.5,
    save_compute=True,
    cache_loops=None,
):
    action, _, t_mod_action, context_action, context_mask_action, freqs_action = model.action_expert.prepare(
        action_tokens=latents_action, timestep=timestep_action,
        context=context, context_mask=context_mask)
    payload = dict(
        action_freqs=freqs_action, action_t_mod=t_mod_action,
        action_context=context_action, action_context_mask=context_mask_action,
        action_attention_mask=action_attention_mask,
    )
    if cache_loops is None:
        cache_loops = cache_loops_from_length(len(video_cache_k), model_loop_layers(model.mot))
    scheduler = model.train_action_scheduler
    sigma = timestep_action.float() / float(scheduler.num_train_timesteps)
    tokens = gate.action_tokens if gate is not None else int(action.shape[1])
    depths = depths_for_mode(mode, action.shape[0], action.device, cache_loops)
    result = action_core_with_exits(
        model.mot, action, payload, video_cache_k, video_cache_v,
        depths=depths, action_tokens_count=tokens,
        gate=gate, sigma=sigma, threshold=threshold,
        save_compute=save_compute, cache_loops=cache_loops,
    )
    if mode in ("adaptive", "gate") and gate is None:
        raise ValueError("Adaptive inference must not construct an Oracle branch")
    return model.action_expert.post(result["action"]), result


class AdaptiveLoopController:
    """Wrap LoopWAM._joint_denoise_core with per-step loop selection."""

    def __init__(
        self,
        model,
        gate: DoubleHeadLoopGate | None = None,
        *,
        mode="adaptive",
        threshold=0.5,
        save_compute=True,
    ):
        self.model = model
        self.gate = gate
        self.mode = mode
        self.threshold = threshold
        self.save_compute = save_compute
        self.last_stats = None
        self._original = None

    def install(self):
        if self._original is not None:
            return self
        self._original = self.model._joint_denoise_core

        def wrapped(*args, **kwargs):
            # Must NOT bind this as a model method. Binding injects the LoopWAM
            # instance as a positional argument and collides with action_condition=.
            kwargs = dict(kwargs)
            kwargs.pop("all_exits", None)
            kwargs.pop("num_loops", None)
            kwargs.pop("split_attention", None)
            return self._denoise(*args, **kwargs)

        self.model._joint_denoise_core = wrapped
        return self

    def uninstall(self):
        if self._original is not None:
            self.model._joint_denoise_core = self._original
            self._original = None
        return self

    def _depths(self, batch, device):
        return depths_for_mode(self.mode, batch, device, cache_loops=4)

    def _denoise(
        self,
        latents_video,
        latents_action,
        timestep_video,
        timestep_action,
        context,
        context_mask,
        attention_mask,
        fuse_vae_embedding_in_latents,
        action_condition=None,
        geometry_residual=None,
        **_ignored,
    ):
        model = self.model
        video, t_video, t_mod_video, context_video, context_mask_video, freqs_video, f_video, h_video, w_video, tpf = model.video_expert.prepare(
            x=latents_video, timestep=timestep_video, context=context,
            context_mask=context_mask, action=action_condition,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents)
        video = model.add_geometry(video, geometry_residual, tpf)
        action, _, t_mod_action, context_action, context_mask_action, freqs_action = model.action_expert.prepare(
            action_tokens=latents_action, timestep=timestep_action,
            context=context, context_mask=context_mask)
        payload = dict(
            video_freqs=freqs_video, action_freqs=freqs_action,
            video_t_mod=t_mod_video, action_t_mod=t_mod_action,
            video_context=context_video, video_context_mask=context_mask_video,
            action_context=context_action, action_context_mask=context_mask_action,
            attention_mask=attention_mask,
        )
        scheduler = model.train_action_scheduler
        sigma = timestep_action.float() / float(scheduler.num_train_timesteps)
        gate = self.gate
        tokens = gate.action_tokens if gate is not None else int(action.shape[1])
        result = joint_core_with_exits(
            model.mot, video, action, payload,
            depths=self._depths(video.shape[0], video.device),
            action_tokens_count=tokens,
            gate=gate, sigma=sigma, threshold=self.threshold,
            save_compute=self.save_compute,
        )
        if self.mode == "adaptive" and gate is None:
            raise ValueError("Adaptive inference must not construct an Oracle branch")
        self.last_stats = {
            "used_depth": result["used_depth"].detach().cpu(),
            "mean_loops": result["mean_loops"],
            "saved_core_compute": result["saved_core_compute"],
            "mode": self.mode,
        }
        return (
            model.video_expert.post(result["video"], t_video, f_video, h_video, w_video),
            model.action_expert.post(result["action"]),
        )

"""Reuse LoopMoT._forward_joint_layer. Do not reimplement attention/FFN."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from looped_wam.recurrence import DEFAULT_LOOP_LAYERS, block_ranges, checkpoint_layer


def model_loop_layers(mot):
    return getattr(mot, "loop_layers", DEFAULT_LOOP_LAYERS)


def apply_layers(mot, indices, video, action, payload):
    """Run existing joint blocks. Matches LoopMoT.forward_joint_core layer()."""

    def layer(index, video_tokens, action_tokens):
        def run(video_tokens, action_tokens, index=index):
            return mot._forward_joint_layer(
                mot.mixtures["video"].blocks[index],
                mot.mixtures["action"].blocks[index],
                video_tokens,
                action_tokens,
                **payload,
            )

        policy = getattr(mot, "activation_checkpointing", False)
        if mot.training and checkpoint_layer(policy, index) and video_tokens.requires_grad:
            return checkpoint(run, video_tokens, action_tokens, use_reentrant=False)
        return run(video_tokens, action_tokens)

    for index in indices:
        video, action = layer(index, video, action)
    return video, action


def run_prelude(mot, video, action, payload):
    pre, _, _ = block_ranges(model_loop_layers(mot))
    return apply_layers(mot, pre, video, action, payload)


def run_core(mot, video, action, payload):
    _, core, _ = block_ranges(model_loop_layers(mot))
    return apply_layers(mot, core, video, action, payload)


def run_coda(mot, video, action, payload):
    _, _, post = block_ranges(model_loop_layers(mot))
    return apply_layers(mot, post, video, action, payload)


def index_payload(payload, batch_index):
    """Keep shared tensors; slice tensors whose leading dim equals the batch."""
    if batch_index is None:
        return payload
    batch = int(batch_index.numel()) if hasattr(batch_index, "numel") else len(batch_index)
    selected = {}
    for key, value in payload.items():
        if hasattr(value, "dim") and value.dim() > 0 and value.shape[0] == batch_index.shape[0] if hasattr(batch_index, "shape") else False:
            selected[key] = value.index_select(0, batch_index)
        elif hasattr(value, "dim") and value.dim() > 0 and hasattr(batch_index, "shape") and value.shape[0] != batch_index.shape[0]:
            selected[key] = value
        else:
            selected[key] = value
    return selected


def select_active(tensor, active):
    index = active.nonzero(as_tuple=False).flatten()
    return tensor.index_select(0, index), index


def scatter_active(full, update, index):
    return full.index_copy(0, index, update.to(full.dtype))


def video_plan_length(loops: int, layers=DEFAULT_LOOP_LAYERS) -> int:
    if loops not in (1, 2, 3, 4):
        raise ValueError("loops must be in 1..4")
    pre, core, post = layers
    return pre + core * loops + post


def cache_loops_from_length(n: int, layers=DEFAULT_LOOP_LAYERS) -> int:
    pre, core, post = layers
    loops, remainder = divmod(n - pre - post, core)
    if remainder or loops not in (1, 2, 3, 4):
        raise ValueError(f"KV cache length {n} does not match a valid plan for {layers}")
    return loops


def slice_video_kv(video_k, video_v, loops, cache_loops=None, *, layers=DEFAULT_LOOP_LAYERS):
    """Prelude + core×loops + the cache's own coda.

    Coda K/V always come from the prefilled video plan (after cache_loops cores),
    not from a hypothetical early-exit video coda.
    """
    if len(video_k) != len(video_v):
        raise ValueError("video K/V cache length mismatch")
    if cache_loops is None:
        cache_loops = cache_loops_from_length(len(video_k), layers)
    if loops not in (1, 2, 3, 4) or loops > cache_loops:
        raise ValueError(f"action loops={loops} incompatible with video cache loops={cache_loops}")
    pre, core, post = layers
    coda = pre + core * cache_loops
    keys = list(video_k[:pre + core * loops]) + list(video_k[coda:coda + post])
    vals = list(video_v[:pre + core * loops]) + list(video_v[coda:coda + post])
    return keys, vals


def apply_action_kv_layers(mot, indices, action, payload, video_k, video_v, kv_offset):
    """Action expert only, attending frozen video K/V. Matches LoopMoT.forward_action_with_video_cache_tensor."""
    expert = mot.mixtures["action"]
    hidden = action
    for extra, index in enumerate(indices):
        step = kv_offset + extra
        if hasattr(mot, "_forward_action_kv_layer"):
            hidden = mot._forward_action_kv_layer(
                index, hidden, video_k[step], video_v[step], payload)
            continue
        block = expert.blocks[index]
        query, key, value, residual, gate, shift, scale, mlp_gate, _ = mot._build_expert_attention_io(
            expert, block, hidden, payload["action_freqs"], payload["action_t_mod"])
        mixed = mot._mixed_attention(
            query,
            torch.cat((video_k[step], key), 1),
            torch.cat((video_v[step], value), 1),
            payload["action_attention_mask"],
        )
        hidden = mot._apply_expert_post_block_tensor(
            block, residual, mixed, gate, shift, scale, mlp_gate,
            payload["action_context"], payload["action_context_mask"])
    return hidden


def run_action_prelude_kv(mot, action, payload, video_k, video_v):
    pre, _, _ = block_ranges(model_loop_layers(mot))
    return apply_action_kv_layers(mot, pre, action, payload, video_k, video_v, 0)


def run_action_core_kv(mot, action, payload, video_k, video_v, loop_index):
    pre, core, _ = block_ranges(model_loop_layers(mot))
    return apply_action_kv_layers(
        mot, core, action, payload, video_k, video_v, len(pre) + len(core) * (int(loop_index) - 1))


def run_action_coda_kv(mot, action, payload, video_k, video_v, cache_loops):
    pre, core, post = block_ranges(model_loop_layers(mot))
    return apply_action_kv_layers(
        mot, post, action, payload, video_k, video_v, len(pre) + len(core) * int(cache_loops))

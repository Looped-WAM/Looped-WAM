"""KV-cache LIBERO action inference with the trained double-head loop gate.

Video is prefilled once at 4 loops. Each action denoising step runs the
prelude, then core loops 1..4, and the gate chooses when to stop. The coda
always runs, attending the prefilled 4-loop video coda. Action injection
before core rounds 2..4 matches this checkpoint's layout.
"""
from __future__ import annotations

import torch

from looped_wam.backends.libero_plus.loopwam.inference import (
    LiberoLoopPolicy, _noise, eef10_to_native7, observation_state10,
    prepare_action_condition, preprocess_cameras)
from looped_wam.recurrence import execution_plan
from looped_wam_gate.gate import DoubleHeadLoopGate
from looped_wam_gate.loop_runner import model_loop_layers


def load_gate(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    gate = DoubleHeadLoopGate(
        int(payload["action_tokens"]),
        int(payload["hidden_dim"]),
        4,
        float(payload["tau_A"]),
    )
    gate.load_state_dict(payload["gate"])
    gate.to(device=device, dtype=torch.float32).eval()
    for parameter in gate.parameters():
        parameter.requires_grad_(False)
    return gate, int(payload["step"])


def _action_layer(mot, x, step, video_k, video_v, action_freqs, action_t_mod,
                  action_context, action_context_mask, action_attention_mask):
    expert = mot.mixtures["action"]
    block = expert.blocks[mot.plan()[step]]
    q, k, v, residual, gate, shift, scale, mlp_gate, _ = mot._build_expert_attention_io(
        expert, block, x, action_freqs, action_t_mod)
    mixed = mot._mixed_attention(
        q, torch.cat((video_k[step], k), 1),
        torch.cat((video_v[step], v), 1), action_attention_mask)
    return mot._apply_expert_post_block_tensor(
        block, residual, mixed, gate, shift, scale, mlp_gate,
        action_context, action_context_mask)


def _forward_action_gated(mot, gate, action_tokens, action_freqs, action_t_mod,
                          action_context, action_context_mask, video_k, video_v,
                          action_attention_mask, sigma, threshold):
    plan = mot.plan()
    layers = model_loop_layers(mot)
    pre, core, post = layers
    if plan != execution_plan(4, layers):
        raise RuntimeError("Gated action path requires a 4-loop video plan")
    if len(video_k) != len(plan) or len(video_v) != len(plan):
        raise RuntimeError("Video KV cache is not a 4-loop prefill")
    x = action_tokens
    for step in range(pre):
        x = _action_layer(mot, x, step, video_k, video_v, action_freqs, action_t_mod,
                          action_context, action_context_mask, action_attention_mask)
    legacy = getattr(mot, "injections", None)
    injection = legacy["action"](x) if legacy is not None else None
    previous = None
    used = 4
    for loop in range(1, 5):
        start = pre + (loop - 1) * core
        if injection is not None and loop > 1:
            x = x + injection
        for step in range(start, start + core):
            x = _action_layer(mot, x, step, video_k, video_v, action_freqs, action_t_mod,
                              action_context, action_context_mask, action_attention_mask)
        used = loop
        if loop == 4:
            break
        hidden = x[:, : gate.action_tokens]
        _, should_exit = gate.decide(hidden, previous, loop, sigma, threshold=threshold)
        previous = hidden.detach()
        if bool(should_exit.reshape(-1)[0].item()):
            break
    for step in range(len(plan) - post, len(plan)):
        x = _action_layer(mot, x, step, video_k, video_v, action_freqs, action_t_mod,
                          action_context, action_context_mask, action_attention_mask)
    return x, used


@torch.inference_mode()
def infer_gated_action_latents(model, gate, first_latents, context, context_mask,
                               normalized_proprio, *, nfe, seed, threshold):
    prepared = prepare_action_condition(
        model, first_latents, context, context_mask, normalized_proprio, loops=4)
    x = _noise((1, 32, 10), seed, model)
    times, deltas = model.infer_action_scheduler.build_inference_schedule(
        nfe, model.device, x.dtype)
    depths = []
    for t, delta in zip(times, deltas):
        timestep = t.unsqueeze(0)
        (
            action_tokens, _ignored, action_t_mod, action_context, action_context_mask, action_freqs,
        ) = model.action_expert.prepare(
            action_tokens=x, timestep=timestep, context=prepared["context"],
            context_mask=prepared["context_mask"])
        sigma = timestep.float() / float(model.infer_action_scheduler.num_train_timesteps)
        hidden, used = _forward_action_gated(
            model.mot, gate, action_tokens, action_freqs, action_t_mod, action_context,
            action_context_mask, prepared["keys"], prepared["values"],
            prepared["action_mask"], sigma, threshold)
        velocity = model.action_expert.post(hidden)
        x = model.infer_action_scheduler.step(velocity, delta, x)
        depths.append(int(used))
    return x[0].float().cpu(), depths


class GatedLiberoPolicy(LiberoLoopPolicy):
    def __init__(self, model, contract, gate, *, gate_checkpoint, gate_step, threshold=0.5, **kwargs):
        super().__init__(model, contract, loops=4, action_backend="kv", **kwargs)
        self.gate = gate
        self.action_backend = "gate"
        self.gate_checkpoint = str(gate_checkpoint)
        self.gate_step = int(gate_step)
        self.gate_threshold = float(threshold)
        self.episode_depths = []

    @classmethod
    def from_checkpoint(cls, *, gate_checkpoint, threshold=0.5, device="cuda:0", **kwargs):
        policy = LiberoLoopPolicy.from_checkpoint(device=device, loops=4, action_backend="kv", **kwargs)
        gate, gate_step = load_gate(gate_checkpoint, policy.model.device)
        return cls(
            policy.model, policy.contract, gate, gate_checkpoint=gate_checkpoint,
            gate_step=gate_step, threshold=threshold, nfe=policy.nfe,
            replan_steps=policy.replan_steps, seed=policy.seed, seed_mode=policy.seed_mode,
            checkpoint_step=policy.checkpoint_step, checkpoint_path=policy.checkpoint_path)

    def reset(self, *, seed=0):
        super().reset(seed=seed)
        self.episode_depths = []

    @torch.inference_mode()
    def predict(self, main, wrist, state10, prompt, *, source="libero", mode="action", seed=None):
        if mode != "action":
            raise ValueError("The gate controls action denoising only")
        context, mask = self.contract.text(prompt)
        normalized = self.contract.normalizer.normalize(state10, state=True)
        pixels = preprocess_cameras(main, wrist, source=source)
        first = self.model.vae.model.encode(pixels.to(self.model.device).unsqueeze(2), self.model.vae.scale)
        action, depths = infer_gated_action_latents(
            self.model, self.gate, first, context, mask, normalized, nfe=self.nfe,
            seed=self.seed if seed is None else seed, threshold=self.gate_threshold)
        self.last_depths = depths
        raw = self.contract.normalizer.denormalize(action.numpy())
        native = eef10_to_native7(raw)
        return dict(
            action_normalized=action.numpy(), action_eef10=raw, action7=native,
            checkpoint_step=self.checkpoint_step, action_loops=depths)

    def act(self, obs, prompt):
        if prompt != self.prompt:
            self.pending.clear()
            self.prompt = prompt
        if not self.pending:
            result = self.predict(
                obs["agentview_image"], obs["robot0_eye_in_hand_image"],
                observation_state10(obs), prompt,
                seed=self.seed + (self.replans if self.seed_mode == "per_replan" else 0))
            self.episode_depths.extend(result["action_loops"])
            self.pending.extend(result["action7"][: self.replan_steps].copy())
            self.replans += 1
        return self.pending.popleft().copy()

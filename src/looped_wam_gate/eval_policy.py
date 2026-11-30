"""RoboTwin policy wrappers: fixed loops, random loops, adaptive gate."""
from __future__ import annotations

import numpy as np
import torch

from looped_wam.backends.robotwin.loopwam.robotwin_inference import CAMERAS, RoboTwinLoopPolicy, preprocess_cameras

from .gate import DoubleHeadLoopGate
from .inference import (
    AdaptiveLoopController,
    denoise_action_kv_with_exits,
    video_prefill_loops_for_mode,
)


class AdaptiveRoboTwinPolicy(RoboTwinLoopPolicy):
    """Same observation contract as RoboTwinLoopPolicy, with loop-selection modes.

    Modes:
      fixed_1..fixed_4  stock infer_action (video KV-cache, matching loop count)
      adaptive          Double-Head Gate on the KV-cache path (default)
      random            per-NFE Uniform{1..video_loops} on the KV-cache path
      force_1 / force_4 KV-cache diagnostics: video prefill and action depth both r
                        so they match Fixed-r, not the old Joint Core path

    path:
      kvcache  video plan() once, action early-exit each NFE (default)
      joint    old AdaptiveLoopController wrapping _joint_denoise_core
    """

    def __init__(
        self,
        *args,
        mode="adaptive",
        gate_checkpoint=None,
        threshold=0.5,
        path="kvcache",
        video_loops=4,
        **kwargs,
    ):
        loops = kwargs.pop("loops", 4)
        super().__init__(*args, loops=loops, **kwargs)
        if path not in ("kvcache", "joint"):
            raise ValueError("path must be 'kvcache' or 'joint'")
        self.mode = mode
        self.path = path
        self.video_loops = int(video_loops)
        self.gate = None
        self.controller = None
        self.threshold = float(threshold)
        self.last_loop_stats = []
        if mode in ("adaptive", "gate"):
            if not gate_checkpoint:
                raise ValueError("Adaptive mode needs --gate-checkpoint")
            payload = torch.load(gate_checkpoint, map_location="cpu", weights_only=False)
            self.gate = DoubleHeadLoopGate(
                payload["action_tokens"], payload["hidden_dim"], 4,
                payload.get("tau_A", threshold)).to(self.device)
            self.gate.load_state_dict(payload["gate"])
            self.gate.eval()
            for parameter in self.gate.parameters():
                parameter.requires_grad_(False)
            if path == "joint":
                self.controller = AdaptiveLoopController(
                    self.model, self.gate, mode="adaptive", threshold=self.gate.threshold)
        elif mode in (
            "force_1", "force_2", "force_3", "force_4", "random",
            "fixed_1", "fixed_2", "fixed_3", "fixed_4",
        ):
            if path == "joint" and (mode.startswith("force") or mode == "random"):
                self.controller = AdaptiveLoopController(
                    self.model, None, mode=mode, threshold=threshold)
        else:
            raise ValueError(f"Unknown mode {mode!r}")

    @torch.inference_mode()
    def predict(self, images, state, instruction, *, seed=0):
        if self.mode in ("fixed_1", "fixed_2", "fixed_3", "fixed_4"):
            self.loops = int(self.mode.rsplit("_", 1)[1])
            self.model.mot.set_inference_loops(self.loops)
            return super().predict(images, state, instruction, seed=seed)
        if self.path == "joint":
            return self._predict_joint_path(images, state, instruction, seed=seed)
        return self._predict_kvcache_path(images, state, instruction, seed=seed)

    def _prepare_obs(self, images, state, instruction, seed):
        state = torch.as_tensor(np.asarray(state), dtype=torch.float32)
        if state.shape != (14,) or not torch.isfinite(state).all():
            raise ValueError("State must contain 14 finite values in the training joint order")
        state = self.normalizer.normalizers["state"]["default"].forward(state)
        context, mask = self.encode_instruction(instruction)
        image = preprocess_cameras(images).to(self.device)
        if image.ndim == 3:
            image = image.unsqueeze(0)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        latents_action = torch.randn(
            (1, 32, self.model.action_expert.action_dim),
            generator=generator, device="cpu", dtype=torch.float32,
        ).to(device=self.device, dtype=self.model.torch_dtype)
        first_frame = self.model._encode_input_image_latents_tensor(input_image=image, tiled=False)
        proprio = state.to(device=self.device, dtype=self.model.torch_dtype)
        if proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)
        context, mask = self.model._append_proprio_to_context(
            context=context, context_mask=mask, proprio=proprio)
        return first_frame, latents_action, context, mask

    @torch.inference_mode()
    def _predict_joint_path(self, images, state, instruction, seed):
        """Legacy Joint Core path. Kept for ablation."""
        first_frame, latents_action, context, mask = self._prepare_obs(
            images, state, instruction, seed)
        fuse = bool(getattr(self.model.video_expert, "fuse_vae_embedding_in_latents", False))
        tpf = (first_frame.shape[-2] // self.model.video_expert.patch_size[1]) * (
            first_frame.shape[-1] // self.model.video_expert.patch_size[2])
        video_seq = (first_frame.shape[-3] // self.model.video_expert.patch_size[0]) * tpf
        attention_mask = self.model._build_mot_attention_mask(
            video_seq, latents_action.shape[1], tpf, first_frame.device)
        timesteps, deltas = self.model.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=self.nfe, device=self.device, dtype=latents_action.dtype)
        controller = self.controller
        controller.install()
        depths = []
        try:
            for step_t, step_delta in zip(timesteps, deltas):
                timestep_video = torch.zeros(
                    (first_frame.shape[0],), dtype=first_frame.dtype, device=self.device)
                timestep_action = step_t.unsqueeze(0).to(
                    dtype=latents_action.dtype, device=self.device)
                _pred_video, pred_action = self.model._joint_denoise_core(
                    first_frame, latents_action, timestep_video, timestep_action,
                    context, mask, attention_mask, fuse, action_condition=None)
                latents_action = self.model.infer_action_scheduler.step(
                    pred_action, step_delta, latents_action)
                if controller.last_stats is not None:
                    depths.append(int(controller.last_stats["used_depth"][0]))
        finally:
            controller.uninstall()
        return self._finalize_actions(latents_action, depths)

    @torch.inference_mode()
    def _predict_kvcache_path(self, images, state, instruction, seed):
        """Video KV-cache once per chunk; action loop depth selected per NFE."""
        first_frame, latents_action, context, mask = self._prepare_obs(
            images, state, instruction, seed)
        cache_loops = video_prefill_loops_for_mode(self.mode, self.video_loops)
        self.model.mot.set_inference_loops(cache_loops)
        fuse = bool(getattr(self.model.video_expert, "fuse_vae_embedding_in_latents", False))
        timestep_video = torch.zeros(
            (first_frame.shape[0],), dtype=first_frame.dtype, device=self.device)
        (
            video_tokens, _t_video, video_t_mod, video_context, video_context_mask,
            video_freqs, _f_video, _h_video, _w_video, tokens_per_frame,
        ) = self.model.video_expert.prepare(
            x=first_frame, timestep=timestep_video, context=context,
            context_mask=mask, action=None, fuse_vae_embedding_in_latents=fuse)
        video_seq_len = int(video_tokens.shape[1])
        attention_mask = self.model._build_mot_attention_mask(
            video_seq_len, latents_action.shape[1], tokens_per_frame, video_tokens.device)
        video_attention_mask = attention_mask[:video_seq_len, :video_seq_len]
        action_attention_mask = attention_mask[video_seq_len:, :]
        geometry = None
        if hasattr(self.model, "geometry_residual"):
            try:
                geometry = self.model.geometry_residual(None, None)
            except TypeError:
                geometry = None
        video_tokens = self.model.add_geometry(video_tokens, geometry, video_tokens.shape[1])
        video_cache_k, video_cache_v = self.model.mot.prefill_video_cache_tensor(
            video_tokens=video_tokens, video_freqs=video_freqs, video_t_mod=video_t_mod,
            video_context=video_context, video_context_mask=video_context_mask,
            video_attention_mask=video_attention_mask)
        timesteps, deltas = self.model.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=self.nfe, device=self.device, dtype=latents_action.dtype)
        depths = []
        for step_t, step_delta in zip(timesteps, deltas):
            timestep_action = step_t.unsqueeze(0).to(
                dtype=latents_action.dtype, device=self.device)
            pred_action, stats = denoise_action_kv_with_exits(
                self.model, latents_action, timestep_action, context, mask,
                video_cache_k, video_cache_v, action_attention_mask,
                mode=self.mode, gate=self.gate, threshold=self.threshold,
                cache_loops=cache_loops)
            latents_action = self.model.infer_action_scheduler.step(
                pred_action, step_delta, latents_action)
            depths.append(int(stats["used_depth"][0]))
        return self._finalize_actions(latents_action, depths)

    def _finalize_actions(self, latents_action, depths):
        self.last_loop_stats = depths
        actions = self.normalizer.normalizers["action"]["default"].backward(
            latents_action[0].float().cpu())
        if tuple(actions.shape) != (32, 14) or not torch.isfinite(actions).all():
            raise FloatingPointError("Policy returned invalid actions")
        return actions.numpy()

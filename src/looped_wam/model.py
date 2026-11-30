"""Looped-WAM model, recurrent execution, and training losses."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .transformer.action_dit import ActionDiT
from .transformer.mot import MoT
from .transformer.wan_video_dit import (
    WanVideoDiT, precompute_freqs_cis, precompute_freqs_cis_3d,
)
from .transformer.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from .config import ModelConfig
from .inputs import prepare_batch
from .recurrence import DEFAULT_LOOP_LAYERS, checkpoint_layer, execution_plan, run_recurrence


class LoopMoT(MoT):
    inference_depths = (1, 2, 3, 4)

    def __init__(self, video, action, activation_checkpointing=True, *,
                 layers=DEFAULT_LOOP_LAYERS):
        super().__init__({"video": video, "action": action})
        if self.num_layers != sum(layers):
            raise ValueError("Each branch must have the configured total number of physical layers")
        self.loop_layers = layers
        self.inference_loops = 4
        self.activation_checkpointing = activation_checkpointing

    def set_inference_loops(self, loops):
        if loops not in self.inference_depths:
            raise ValueError(f"Expected a loop count from {self.inference_depths}")
        self.inference_loops = loops

    def plan(self):
        return execution_plan(self.inference_loops, self.loop_layers)

    def forward_joint_core(self, video_tokens, action_tokens, *, all_exits=False,
                           num_loops=None, **payload):
        loops = self.inference_loops if num_loops is None else num_loops
        if loops not in self.inference_depths or (all_exits and loops != 4):
            raise ValueError(f"Expected an inference depth from {self.inference_depths} or four training exits")

        def layer(index, v, a):
            # Bind the physical index: checkpoint recomputes this callable in backward.
            def run(v, a, index=index):
                return self._forward_joint_layer(
                    self.mixtures["video"].blocks[index],
                    self.mixtures["action"].blocks[index], v, a, **payload)
            if self.training and checkpoint_layer(self.activation_checkpointing, index) and torch.is_grad_enabled():
                return checkpoint(run, v, a, use_reentrant=False)
            return run(v, a)

        return run_recurrence((video_tokens, action_tokens), layer, loops,
                              layers=self.loop_layers,
                              all_exits=all_exits)

    def forward(self, embeds_all, attention_mask, freqs_all, context_all, t_mod_all):
        v, a = self.forward_joint_core(
            embeds_all["video"], embeds_all["action"],
            video_freqs=freqs_all["video"], action_freqs=freqs_all["action"],
            video_t_mod=t_mod_all["video"], action_t_mod=t_mod_all["action"],
            video_context=context_all["video"]["context"],
            video_context_mask=context_all["video"]["mask"],
            action_context=context_all["action"]["context"],
            action_context_mask=context_all["action"]["mask"], attention_mask=attention_mask)
        return {"video": v, "action": a}

    def prefill_video_cache_tensor(self, video_tokens, video_freqs, video_t_mod,
                                   video_context, video_context_mask, video_attention_mask):
        expert = self.mixtures["video"]
        x = video_tokens
        ks, vs = [], []
        for i in self.plan():
            block = expert.blocks[i]
            q, k, v, residual, gate, shift, scale, mlp_gate, _ = self._build_expert_attention_io(
                expert, block, x, video_freqs, video_t_mod)
            mixed = self._mixed_attention(q, k, v, video_attention_mask)
            x = self._apply_expert_post_block_tensor(
                block, residual, mixed, gate, shift, scale, mlp_gate,
                video_context, video_context_mask)
            ks.append(k); vs.append(v)
        return ks, vs

    def forward_action_with_video_cache_tensor(self, action_tokens, action_freqs, action_t_mod,
                                               action_context, action_context_mask,
                                               video_cache_k, video_cache_v, action_attention_mask):
        plan = self.plan()
        if len(video_cache_k) != len(plan) or len(video_cache_v) != len(plan):
            raise ValueError("KV cache belongs to a different loop count")
        expert = self.mixtures["action"]
        x = action_tokens
        for step, i in enumerate(plan):
            block = expert.blocks[i]
            q, k, v, residual, gate, shift, scale, mlp_gate, _ = self._build_expert_attention_io(
                expert, block, x, action_freqs, action_t_mod)
            mixed = self._mixed_attention(q, torch.cat((video_cache_k[step], k), 1),
                                           torch.cat((video_cache_v[step], v), 1), action_attention_mask)
            x = self._apply_expert_post_block_tensor(
                block, residual, mixed, gate, shift, scale, mlp_gate,
                action_context, action_context_mask)
        return x

    def prefill_video_cache(self, video_tokens, video_freqs, video_t_mod,
                           video_context_payload, video_attention_mask):
        ks, vs = self.prefill_video_cache_tensor(
            video_tokens, video_freqs, video_t_mod, video_context_payload["context"],
            video_context_payload["mask"], video_attention_mask)
        return [dict(k=k, v=v) for k, v in zip(ks, vs)]

    def forward_action_with_video_cache(self, action_tokens, action_freqs, action_t_mod,
                                        action_context_payload, video_kv_cache,
                                        attention_mask, video_seq_len):
        return self.forward_action_with_video_cache_tensor(
            action_tokens, action_freqs, action_t_mod, action_context_payload["context"],
            action_context_payload["mask"], [x["k"] for x in video_kv_cache],
            [x["v"] for x in video_kv_cache], attention_mask[video_seq_len:])

class LatentSpec(nn.Module):
    """VAE geometry only; frozen encoders belong to the calling trainer."""
    temporal_downsample_factor = 4
    upsampling_factor = 16


class LoopedWAM(nn.Module):
    def __init__(self, video, action, mot, config: ModelConfig):
        super().__init__()
        self.method_config = config
        self.video_expert, self.action_expert = video, action
        self.mot = mot
        self.dit = mot  # Optimizer and freezing integrations use this alias.
        self.proprio_dim, self.text_dim = config.proprio_dim, config.text_dim
        self.proprio_encoder = (nn.Linear(config.proprio_dim, config.text_dim)
                                if config.proprio_dim is not None else None)
        self.vae = LatentSpec()
        self.train_video_scheduler = WanContinuousFlowMatchScheduler(shift=config.video_shift)
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(shift=config.action_shift)
        self.loss_lambda_video = config.loss_lambda_video
        self.loss_lambda_action = config.loss_lambda_action
        self.split_training_attention = config.split_training_attention
        self.initialization_report = None

    @property
    def device(self):
        return next(self.mot.parameters()).device

    @property
    def torch_dtype(self):
        return next(self.mot.parameters()).dtype

    def build_inputs(self, sample, tiled=False):
        if tiled:
            raise ValueError("Encode RGB outside the method; tiled VAE encoding belongs to the caller")
        return prepare_batch(self, sample)

    def forward(self, sample):
        return self.training_loss(sample)

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype) # [B, 1, D]
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        if hasattr(self, "native_config"):
            layout = self.video_expert.native_views.layout
            if video_tokens_per_frame != layout.tokens_per_frame or video_seq_len % video_tokens_per_frame:
                raise ValueError("Native layout and sequence lengths do not match")
            return layout.joint_mask(video_seq_len // video_tokens_per_frame, action_seq_len, device)
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

        # video -> video
        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        # action -> action
        mask[video_seq_len:, video_seq_len:] = True
        # action -> first-frame video only
        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        mask[video_seq_len:, :first_frame_tokens] = True
        return mask

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(device=video_loss_token.device, dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    @staticmethod
    def add_geometry(tokens, residual, tokens_per_frame):
        if residual is None:
            return tokens
        if tokens_per_frame != 120 or residual.shape != (tokens.shape[0], 120, tokens.shape[2]):
            raise ValueError("Geometry requires the 384x320 RoboTwin canvas (120 observation tokens)")
        return torch.cat((tokens[:, :120] + residual.to(tokens), tokens[:, 120:]), dim=1)

    def _joint_denoise_core(self, latents_video, latents_action, timestep_video,
                            timestep_action, context, context_mask, attention_mask,
                            fuse_vae_embedding_in_latents, action_condition=None,
                            geometry_residual=None, all_exits=False, num_loops=None,
                            split_attention=False):
        v, tv, tmv, cv, cmv, fv, f, h, w, tpf = self.video_expert.prepare(
            x=latents_video, timestep=timestep_video, context=context,
            context_mask=context_mask, action=action_condition,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents)
        v = self.add_geometry(v, geometry_residual, tpf)
        a, _, tma, ca, cma, fa = self.action_expert.prepare(
            action_tokens=latents_action, timestep=timestep_action,
            context=context, context_mask=context_mask)
        result = self.mot.forward_joint_core(
            v, a, video_freqs=fv, action_freqs=fa, video_t_mod=tmv,
            action_t_mod=tma, video_context=cv, video_context_mask=cmv,
            action_context=ca, action_context_mask=cma, attention_mask=attention_mask,
            all_exits=all_exits, num_loops=num_loops,
            first_frame_tokens=tpf if split_attention else None)
        def post(pair):
            return self.video_expert.post(pair[0], tv, f, h, w), self.action_expert.post(pair[1])
        return [post(pair) for pair in result] if all_exits else post(result)

    def training_loss(self, sample, tiled=False):
        inp = self.build_inputs(sample, tiled=tiled)
        clean, action = inp["input_latents"], inp["action"]
        b = clean.shape[0]
        nv, na = torch.randn_like(clean), torch.randn_like(action)
        tv = self.train_video_scheduler.sample_training_t(b, self.device, clean.dtype)
        ta = self.train_action_scheduler.sample_training_t(b, self.device, action.dtype)
        xv = self.train_video_scheduler.add_noise(clean, nv, tv)
        xa = self.train_action_scheduler.add_noise(action, na, ta)
        yv = self.train_video_scheduler.training_target(clean, nv, tv)
        ya = self.train_action_scheduler.training_target(action, na, ta)
        prefix = inp["first_frame_latents"]
        if prefix is not None:
            xv[:, :, :1] = prefix
            yv = yv[:, :, 1:]
        pt, ph, pw = self.video_expert.patch_size
        tpf = (xv.shape[-2] // ph) * (xv.shape[-1] // pw)
        split_attention = self.split_training_attention
        mask = None if split_attention else self._build_mot_attention_mask(
            (xv.shape[-3] // pt) * tpf, xa.shape[1], tpf, xv.device)
        predictions = self._joint_denoise_core(
            xv, xa, tv, ta, inp["context"], inp["context_mask"], mask,
            inp["fuse_vae_embedding_in_latents"], action_condition=action,
            all_exits=True, num_loops=4, split_attention=split_attention)
        wv = self.train_video_scheduler.training_weight(tv).float()
        wa = self.train_action_scheduler.training_weight(ta).float()
        metrics, videos, actions = {}, [], []
        for k, (pv, pa) in enumerate(predictions, 1):
            if prefix is not None:
                pv = pv[:, :, 1:]
            lv = self._compute_video_loss_per_sample(pv, yv, inp["image_is_pad"], prefix is None)
            lv = (lv * wv).mean()
            la = F.mse_loss(pa.float(), ya.float(), reduction="none").mean(2)
            if inp["action_is_pad"] is not None:
                valid = (~inp["action_is_pad"]).to(la)
                la = (la*valid).sum(1)/valid.sum(1).clamp_min(1)
            else:
                la = la.mean(1)
            la = (la*wa).mean()
            lv, la = self.loss_lambda_video*lv, self.loss_lambda_action*la
            videos.append(lv)
            actions.append(la)
            metrics[f"exit_{k}_video"] = lv.detach()
            metrics[f"exit_{k}_action"] = la.detach()
        video_loss = videos[-1] + torch.stack(videos[:-1]).mean()
        action_loss = actions[-1] + torch.stack(actions[:-1]).mean()
        metrics.update(loss_video=video_loss.detach(), loss_action=action_loss.detach())
        return video_loss + action_loss, metrics

    def save_checkpoint(self, path, *, step=None, metadata=None, overwrite=False):
        """Export method weights on rank 0; the caller saves optimizer/RNG/data state."""
        import os
        from pathlib import Path
        target = Path(path)
        if target.exists() and not overwrite:
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        payload = dict(mot=self.mot.state_dict(), loop_config=dict(self.method_config.layout),
                       model_config=self.method_config.to_dict(), step=step,
                       torch_dtype=str(self.torch_dtype), metadata=metadata or {})
        if self.initialization_report and self.initialization_report.get("action_initialization") == "random":
            payload["training_stage"] = 2
            payload["initialization"] = dict(self.initialization_report)
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        try:
            torch.save(payload, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def load_checkpoint(self, path):
        """Strict weight continuation without replacing optimizer parameter objects."""
        from .initialization import read_checkpoint, checkpoint_states, validate_module_state
        payload = read_checkpoint(path)
        if "model_config" in payload:
            performance = {"activation_checkpointing", "split_training_attention"}
            saved_config = ModelConfig(**payload["model_config"])
            saved = {k: v for k, v in saved_config.to_dict().items() if k not in performance}
            current = {k: v for k, v in self.method_config.to_dict().items() if k not in performance}
            if saved != current:
                raise ValueError("Continuation requires matching method and robot-interface configuration")
        if "mot" in payload:
            if not self.method_config.matches_layout(payload.get("loop_config")):
                raise ValueError("Continuation requires the same loop architecture")
            validate_module_state(self.mot, payload["mot"], "mot")
            proprio = payload.get("proprio_encoder")
        else:
            video, action, proprio = checkpoint_states(payload, "loop", self.method_config)
            validate_module_state(self.video_expert, video, "video")
            validate_module_state(self.action_expert, action, "action")
        if self.proprio_encoder is not None:
            validate_module_state(self.proprio_encoder, proprio, "proprio")
        elif proprio is not None:
            raise ValueError("Checkpoint uses a proprio encoder")
        if "mot" in payload:
            self.mot.load_state_dict(payload["mot"], strict=True)
        else:
            self.video_expert.load_state_dict(video, strict=True)
            self.action_expert.load_state_dict(action, strict=True)
        if self.proprio_encoder is not None:
            self.proprio_encoder.load_state_dict(proprio, strict=True)
        return payload


LoopWAM = LoopedWAM

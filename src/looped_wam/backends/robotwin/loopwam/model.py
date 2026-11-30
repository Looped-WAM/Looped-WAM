from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from looped_wam.transformer.action_dit import ActionDiT
from looped_wam.backends.policy import PolicyModel
from looped_wam.transformer.mot import MoT
from looped_wam.transformer.wan_video_dit import (
    WanVideoDiT, precompute_freqs_cis, precompute_freqs_cis_3d,
)

LAYOUT = dict(prelude=5, core=5, coda=5, max_loops=4,
              injection="none", exits="final_plus_mean_of_earlier_per_modality")
PRETRAINED_LAYOUT = dict(prelude=5, core=5, coda=5, max_loops=4,
                         injection="shared_W_RMSNorm_prelude_before_rounds_2_to_4",
                         injection_scale=0.1, exits="all_four_full_codas_equal_GT_loss")


class LoopMoT(MoT):
    def __init__(self, video, action, activation_checkpointing=True):
        super().__init__({"video": video, "action": action})
        if self.num_layers != 15:
            raise ValueError("5+5x4+5 requires exactly 15 physical blocks per branch")
        self.inference_loops = 4
        self.activation_checkpointing = activation_checkpointing

    def set_inference_loops(self, loops):
        if loops not in (1, 2, 3, 4, 6):
            raise ValueError("loops must be in 1..4 or 6")
        self.inference_loops = loops

    def plan(self):
        return list(range(5)) + list(range(5, 10)) * self.inference_loops + list(range(10, 15))

    def forward_joint_core(self, video_tokens, action_tokens, *, all_exits=False,
                           num_loops=None, **payload):
        loops = self.inference_loops if num_loops is None else num_loops
        if loops not in (1, 2, 3, 4, 6) or (all_exits and loops != 4):
            raise ValueError("All-exit training needs four loops")

        def layer(index, v, a):
            # Bind the physical index: checkpoint recomputes this callable in backward.
            def run(v, a, index=index):
                return self._forward_joint_layer(
                    self.mixtures["video"].blocks[index],
                    self.mixtures["action"].blocks[index], v, a, **payload)
            policy = self.activation_checkpointing
            enabled = (
                policy is True or policy == "all"
                or (policy == "alternating" and index % 2 == 0)
                or (policy == "two-thirds" and index % 3 != 2)
            )
            if self.training and enabled and torch.is_grad_enabled():
                return checkpoint(run, v, a, use_reentrant=False)
            return run(v, a)

        v, a = video_tokens, action_tokens
        for i in range(5):
            v, a = layer(i, v, a)
        exits = []
        for k in range(loops):
            for i in range(5, 10):
                v, a = layer(i, v, a)
            if all_exits or k == loops - 1:
                cv, ca = v, a
                for i in range(10, 15):
                    cv, ca = layer(i, cv, ca)
                exits.append((cv, ca))
            # The next round consumes core state, never the coda output.
        return exits if all_exits else exits[-1]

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


class CacheOnlyVAE(nn.Module):
    temporal_downsample_factor = 4
    upsampling_factor = 16

    def encode(self, *args, **kwargs):
        raise RuntimeError("Cache-only training requires validated encoded_latents")


class LoopWAM(PolicyModel):
    def _clear_inference_graphs(self):
        runtime = getattr(self, "_loop_action_runtime", None)
        if runtime is not None:
            runtime.clear()

    def _apply(self, fn):
        self._clear_inference_graphs()
        return super()._apply(fn)

    def load_state_dict(self, *args, **kwargs):
        self._clear_inference_graphs()
        return super().load_state_dict(*args, **kwargs)

    def train(self, mode=True):
        if mode:
            self._clear_inference_graphs()
        return super().train(mode)

    def configure_inference(self, backend="cudagraph", *, max_graphs=5, fused_ops=True):
        """Select baseline/eager/cudagraph; clear captures before moving/reloading weights.

        CUDA graphs specialize by loop count, tensor shapes, NFE, and sigma shift.
        A new specialization captures on first use; existing ones replay immediately.
        """
        if backend not in ("baseline", "eager", "cudagraph"):
            raise ValueError("inference backend must be baseline, eager, or cudagraph")
        previous = getattr(self, "_loop_action_runtime", None)
        if previous is not None:
            previous.clear()
        if backend == "baseline":
            self._loop_action_runtime = None
        else:
            from .optimized_inference import LoopActionRuntime
            self._loop_action_runtime = LoopActionRuntime(
                self, mode=backend, max_graphs=max_graphs, fused_ops=fused_ops)
        return self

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

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = dict(mot=self.mot.state_dict(), proprio_encoder=self.proprio_encoder.state_dict(),
                       loop_config=LAYOUT, step=step, torch_dtype=str(self.torch_dtype))
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None, **kwargs):
        self._clear_inference_graphs()
        payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if payload.get("loop_config") != LAYOUT:
            raise ValueError("Loop checkpoint configuration mismatch")
        return super().load_checkpoint(path, optimizer=optimizer, **kwargs)


def expert_configs(tiny=False):
    action_dim = 14
    common = dict(num_layers=15, text_dim=16 if tiny else 4096,
                  freq_dim=16 if tiny else 256, eps=1e-6,
                  num_heads=4 if tiny else 24, attn_head_dim=8 if tiny else 128)
    video = dict(common, hidden_dim=32 if tiny else 3072, ffn_dim=64 if tiny else 14336,
                 in_dim=48, out_dim=48, patch_size=(1, 2, 2), has_image_input=False,
                 seperated_timestep=True, fuse_vae_embedding_in_latents=True,
                 video_attention_mask_mode="first_frame_causal", action_conditioned=False,
                 action_dim=action_dim)
    action = dict(common, hidden_dim=16 if tiny else 1024,
                  ffn_dim=32 if tiny else 4096, action_dim=action_dim)
    return video, action


def make_model(init_path=None, *, tiny=False, device="cpu", dtype=torch.bfloat16,
               activation_checkpointing=True, split_training_attention=True):
    vc, ac = expert_configs(tiny)
    if init_path is not None:
        payload = torch.load(init_path, map_location="cpu", mmap=True, weights_only=False)
        layout = payload["loop_config"]
        if layout not in (PRETRAINED_LAYOUT, LAYOUT):
            raise ValueError("Initialization loop configuration mismatch")
        with torch.device("meta"):
            video, action = WanVideoDiT(**vc), ActionDiT(**ac)
        video.load_state_dict(payload["video"], assign=True, strict=True)
        if layout == LAYOUT:
            action_state = payload["action"]
            proprio_state = payload["proprio"]
        else:
            # LIBERO initialization can alias unchanged Video and Action tensors.
            video_storage = {v.untyped_storage().data_ptr() for v in payload["video"].values()}
            action_state = {
                k: v.clone() if v.untyped_storage().data_ptr() in video_storage else v
                for k, v in payload["action"].items()
                if not k.startswith(ActionDiT.ACTION_BACKBONE_SKIP_PREFIXES)
            }
            # Recreate the 14-D interfaces in the order used by the original run.
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                torch.manual_seed(42)
                encoder = nn.Linear(14, ac["hidden_dim"]).to(dtype)
                head = nn.Linear(ac["hidden_dim"], 14).to(dtype)
                proprio = nn.Linear(14, vc["text_dim"]).to(dtype)
            action_state.update({f"action_encoder.{k}": v for k, v in encoder.state_dict().items()})
            action_state.update({f"head.{k}": v for k, v in head.state_dict().items()})
            proprio_state = proprio.state_dict()
        action.load_state_dict(action_state, assign=True, strict=True)
        video.freqs = precompute_freqs_cis_3d(vc["attn_head_dim"])
        action.freqs = precompute_freqs_cis(ac["attn_head_dim"], end=1024)
    else:
        video, action = WanVideoDiT(**vc), ActionDiT(**ac)
    mot = LoopMoT(video, action, activation_checkpointing).to(dtype=dtype)
    model = LoopWAM(video, action, mot, CacheOnlyVAE(), text_dim=vc["text_dim"],
                        proprio_dim=14, device=device, torch_dtype=dtype,
                        action_train_shift=1., action_infer_shift=1.)
    if init_path is not None:
        model.proprio_encoder.load_state_dict(proprio_state, strict=True)
    model.split_training_attention = split_training_attention
    from .cache import install_cached_inputs
    return install_cached_inputs(model)

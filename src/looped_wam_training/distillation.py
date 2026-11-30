"""Stage 1: distill the Wan video velocity into a recurrent video backbone."""
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from looped_wam.config import expert_configs
from looped_wam.initialization import VIDEO_BACKBONE_FORMAT, read_checkpoint
from looped_wam.inputs import prepare_video_inputs
from looped_wam.model import WanContinuousFlowMatchScheduler, WanVideoDiT, precompute_freqs_cis_3d
from looped_wam.recurrence import checkpoint_layer, run_recurrence


def _teacher_state(path):
    path = Path(path)
    if path.is_dir():
        path = path / "diffusion_pytorch_model.safetensors.index.json"
    if path.suffix not in (".json", ".safetensors"):
        payload = read_checkpoint(path)
        return payload.get("video", payload.get("dit", payload))
    from safetensors.torch import load_file

    if path.suffix == ".safetensors":
        return load_file(str(path))
    weight_map = json.loads(path.read_text())["weight_map"]
    state = {}
    for filename in sorted(set(weight_map.values())):
        if Path(filename).name != filename:
            raise ValueError(f"Expected a local Wan shard name, got {filename}")
        shard = load_file(str(path.parent / filename))
        if shard.keys() & state.keys():
            raise ValueError(f"Duplicate Wan weight in {filename}")
        state.update(shard)
    if state.keys() != weight_map.keys():
        raise ValueError("Wan index does not match the supplied shards")
    return state


class DistilledVideo(nn.Module):
    def __init__(self, teacher, student, config, temperature):
        super().__init__()
        self.teacher = teacher.eval().requires_grad_(False)
        self.student = student
        self.config = config
        self.temperature = temperature
        self.scheduler = WanContinuousFlowMatchScheduler(shift=config.video_shift)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def _predict_student(self, noisy, timestep, context, context_mask):
        tokens, time, modulation, text, text_mask, freqs, frames, height, width, per_frame = (
            self.student.prepare(noisy, timestep, context, context_mask, fuse_vae_embedding_in_latents=True))
        mask = self.student.build_video_to_video_mask(tokens.shape[1], per_frame, tokens.device)
        policy = self.config.activation_checkpointing
        depth = self.config.layout["max_loops"]

        def run_block(index, value):
            block = self.student.blocks[index]
            kwargs = dict(context_mask=text_mask, self_attn_mask=mask)
            if self.training and checkpoint_layer(policy, index) and torch.is_grad_enabled():
                return (checkpoint(block, value, text, modulation, freqs, use_reentrant=False, **kwargs),)
            return (block(value, text, modulation, freqs, **kwargs),)

        tokens, = run_recurrence((tokens,), run_block, depth, layers=self.config.loop_layers)
        return self.student.post(tokens, time, frames, height, width)

    def forward(self, sample):
        parameter = self.student.patch_embedding.weight
        clean, context, context_mask, padding = prepare_video_inputs(
            sample, text_dim=self.config.text_dim, device=parameter.device, dtype=parameter.dtype)
        timestep = self.scheduler.sample_training_t(clean.shape[0], clean.device, clean.dtype)
        noisy = self.scheduler.add_noise(clean, torch.randn_like(clean), timestep)
        noisy[:, :, :1] = clean[:, :, :1]
        with torch.no_grad():
            teacher_device = self.teacher.patch_embedding.weight.device
            target = self.teacher(
                noisy.to(teacher_device), timestep.to(teacher_device),
                context.to(teacher_device), context_mask.to(teacher_device),
                fuse_vae_embedding_in_latents=True,
            ).to(parameter.device)
        prediction = self._predict_student(noisy, timestep, context, context_mask)
        teacher_log_probs = F.log_softmax(target[:, :, 1:].float() / self.temperature, dim=1)
        student_log_probs = F.log_softmax(prediction[:, :, 1:].float() / self.temperature, dim=1)
        kl = F.kl_div(student_log_probs, teacher_log_probs, log_target=True, reduction="none")
        frame_kl = kl.sum(dim=1).mean(dim=(-1, -2))
        if padding is None:
            per_sample = frame_kl.mean(dim=1)
        else:
            valid = ~padding[:, 1:].reshape(*frame_kl.shape, 4).all(dim=-1)
            per_sample = (frame_kl * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        loss = per_sample.mean() * self.temperature ** 2
        return loss, {"loss_kl": loss.detach()}

    def save_checkpoint(self, path, *, step):
        payload = {
            "format": VIDEO_BACKBONE_FORMAT,
            "loop_config": dict(self.config.layout),
            "tiny": self.config.tiny,
            "step": step,
            "objective": "teacher_to_student_channel_kl",
            "temperature": self.temperature,
            "video": self.student.state_dict(),
        }
        path = Path(path)
        temporary = path.with_suffix(".pt.tmp")
        try:
            torch.save(payload, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def build_distiller(config, *, teacher_path, temperature=1.0, device="cpu", dtype=torch.float32,
                    teacher_device=None):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    video_config, _ = expert_configs(config)
    teacher_config = dict(video_config, num_layers=30, video_attention_mask_mode="bidirectional")
    if teacher_path is None and not config.tiny:
        raise ValueError("A Wan2.2-TI2V-5B teacher checkpoint is required")
    with torch.device("meta" if teacher_path is not None else "cpu"):
        teacher = WanVideoDiT(**teacher_config)
    if teacher_path is not None:
        teacher.load_state_dict(_teacher_state(teacher_path), strict=True, assign=True)
    teacher.freqs = precompute_freqs_cis_3d(video_config["attn_head_dim"])
    teacher.to(device=teacher_device or device, dtype=dtype)

    with torch.device("meta"):
        student = WanVideoDiT(**video_config)
    layer_map = {layer: index for index, layer in enumerate(config.teacher_layers)}
    state = {}
    for key, tensor in teacher.state_dict().items():
        if key.startswith("blocks."):
            _, physical_layer, suffix = key.split(".", 2)
            if int(physical_layer) not in layer_map:
                continue
            key = f"blocks.{layer_map[int(physical_layer)]}.{suffix}"
        state[key] = tensor.to(device=device, copy=True)
    student.load_state_dict(state, strict=True, assign=True)
    student.freqs = tuple(freq.to(device=device) for freq in teacher.freqs)
    return DistilledVideo(teacher, student, config, temperature)

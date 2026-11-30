"""RoboTwin RGB/state inference with the checkpoint's original LoopMoT and sampler."""

from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.functional import resize

from looped_wam.preprocessing.normalizer import LinearNormalizer
from looped_wam.preprocessing.statistics import robotwin_moments
from looped_wam.initialization import stage2_inference_config, stage2_inference_mot
from .model import (
    LAYOUT, LoopWAM, LoopMoT, expert_configs, WanVideoDiT, ActionDiT,
    precompute_freqs_cis, precompute_freqs_cis_3d,
)
from .robotwin_inputs import RoboTwinEncoders

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {}"


def preprocess_cameras(images):
    views = []
    for camera, size in zip(CAMERAS, ((256, 320), (128, 160), (128, 160))):
        image = np.asarray(images[camera])
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"{camera} must be an HWC uint8 RGB image")
        video = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255
        video = (video * 255).to(torch.uint8).float() / 255
        views.append(resize(resize(video, [240, 320], antialias=True), list(size), antialias=True))
    canvas = torch.cat((views[0], torch.cat(views[1:], dim=-1)), dim=-2)
    return (canvas * 2 - 1).contiguous().to(torch.bfloat16)


def load_policy(checkpoint, vae, device):
    payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    stage2 = payload.get("training_stage") == 2
    if payload["torch_dtype"] != "torch.bfloat16" or (not stage2 and payload["loop_config"] != LAYOUT):
        raise ValueError("Checkpoint architecture or precision differs from this release")
    video_config, action_config = expert_configs()
    if stage2:
        config = stage2_inference_config(payload, variant="robotwin")
        video_config["num_layers"] = action_config["num_layers"] = config.num_layers
    with torch.device("meta"):
        video = WanVideoDiT(**video_config)
        action = ActionDiT(**action_config)
        if stage2:
            mot = stage2_inference_mot(payload, video, action, variant="robotwin")
        else:
            mot = LoopMoT(video, action, activation_checkpointing=False)
    mot.load_state_dict(payload["mot"], assign=True, strict=True)
    video.freqs = precompute_freqs_cis_3d(video_config["attn_head_dim"])
    action.freqs = precompute_freqs_cis(action_config["attn_head_dim"], end=1024)
    model = LoopWAM(
        video, action, mot, vae, text_dim=4096, proprio_dim=14,
        device=device, torch_dtype=torch.bfloat16,
        video_train_shift=5., video_infer_shift=5., action_train_shift=1., action_infer_shift=1.,
    )
    model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
    return model.eval().requires_grad_(False), int(payload["step"])


class RoboTwinLoopPolicy:
    def __init__(self, checkpoint, *, vae, text, tokenizer, dataset_stats,
                 device="cuda:0", text_device=None, loops=4, nfe=20,
                 inference="baseline"):
        if loops not in (1, 2, 3, 4, 6) or nfe < 1:
            raise ValueError("Choose loops in 1..4 or 6 and a positive denoising step count")
        if inference not in ("baseline", "fast"):
            raise ValueError("inference must be baseline or fast")
        self.device = torch.device(device)
        self.text_device = torch.device(text_device or device)
        self.loops, self.nfe = loops, nfe
        self.inference = inference
        self.encoders = RoboTwinEncoders(
            vae, text, tokenizer, self.text_device, vae_mode="eager", vae_batch=1)
        self.encoders.vae.to(self.device)
        self.model, self.checkpoint_step = load_policy(checkpoint, self.encoders.vae, self.device)
        if inference == "fast":
            self.model.configure_inference("cudagraph", max_graphs=5, fused_ops=True)
        else:
            self.model.configure_inference("baseline")
        moments = robotwin_moments(Path(dataset_stats))
        self.normalizer = LinearNormalizer(
            {"action": [{"key": "default"}], "state": [{"key": "default"}]},
            False, "z-score", None, {key: {"default": {"global_mean": mean, "global_std": std}}
                                      for key, (mean, std) in moments.items()})
        self.cached_instruction = None
        self.cached_context = None

    @torch.inference_mode()
    def encode_instruction(self, instruction):
        if "@" in instruction:
            instruction = instruction.split("@")[1]
        if instruction != self.cached_instruction:
            ids, mask = self.encoders.tokenizer(
                [PROMPT.format(instruction)], return_mask=True, add_special_tokens=True)
            mask = mask.to(self.text_device, dtype=torch.bool)
            context = self.encoders.text_encoder(ids.to(self.text_device), mask)
            context = context.masked_fill(~mask.unsqueeze(-1), 0)
            self.cached_context = context.to(self.device)
            self.cached_instruction = instruction
        return self.cached_context, torch.ones((1, 128), device=self.device, dtype=torch.bool)

    @torch.inference_mode()
    def predict(self, images, state, instruction, *, seed=0):
        state = torch.as_tensor(np.asarray(state), dtype=torch.float32)
        if state.shape != (14,) or not torch.isfinite(state).all():
            raise ValueError("State must contain 14 finite values in the training joint order")
        state = self.normalizer.normalizers["state"]["default"].forward(state)
        context, mask = self.encode_instruction(instruction)
        self.model.mot.set_inference_loops(self.loops)
        result = self.model.infer_action(
            prompt=None, input_image=preprocess_cameras(images), action_horizon=32,
            proprio=state, context=context, context_mask=mask,
            num_inference_steps=self.nfe, seed=seed, rand_device="cpu",
            compile_action_infer=False)
        actions = self.normalizer.normalizers["action"]["default"].backward(result["action"])
        if actions.shape != (32, 14) or not torch.isfinite(actions).all():
            raise FloatingPointError("Policy returned invalid actions")
        return actions.numpy()

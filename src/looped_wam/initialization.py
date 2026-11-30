"""Strict loop checkpoints and explicit 30-layer Wan warm starts."""
from pathlib import Path

import torch
from torch import nn

from .config import SOURCE_LAYERS, ModelConfig, expert_configs
from .model import (LoopedWAM, LoopMoT, ActionDiT, WanVideoDiT,
                    precompute_freqs_cis, precompute_freqs_cis_3d)


ROBOT_ACTION_KEYS = ("action_encoder.weight", "action_encoder.bias", "head.weight", "head.bias")
VIDEO_BACKBONE_FORMAT = "looped-wam/video-backbone/v1"


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def checkpoint_states(payload, source_format, config=None):
    config = config or ModelConfig()
    if source_format == "fastwam_30":
        source_format = "wan_30"
    if source_format == "loop":
        if not config.matches_layout(payload.get("loop_config")):
            raise ValueError("Expected a checkpoint with the same loop layout")
        if "video" in payload and "action" in payload:
            return dict(payload["video"]), dict(payload["action"]), payload.get("proprio")
    elif source_format != "wan_30":
        raise ValueError("init_format must be 'loop' or 'wan_30'")
    if "mot" not in payload:
        raise ValueError("Checkpoint must contain mot, or extracted video/action loop experts")
    mot = payload["mot"]
    prefixes = ("mixtures.video.", "mixtures.action.")
    if any(not name.startswith(prefixes) for name in mot):
        raise ValueError("Unexpected MoT components; geometry, gates, and injection are not part of this method")
    experts = []
    for branch in ("video", "action"):
        prefix = f"mixtures.{branch}."
        state = {name[len(prefix):]: value for name, value in mot.items() if name.startswith(prefix)}
        layers = {int(name.split(".", 2)[1]) for name in state if name.startswith("blocks.")}
        expected = set(range(30 if source_format == "wan_30" else config.num_layers))
        if layers != expected:
            raise ValueError(f"{branch} must have exactly {len(expected)} source layers")
        if source_format == "wan_30":
            selected = {}
            mapping = {source: target for target, source in enumerate(config.teacher_layers)}
            for name, value in state.items():
                if name.startswith("blocks."):
                    _, layer, suffix = name.split(".", 2)
                    if int(layer) not in mapping:
                        continue
                    name = f"blocks.{mapping[int(layer)]}.{suffix}"
                selected[name] = value
            state = selected
        experts.append(state)
    return *experts, payload.get("proprio_encoder")


def _reset_interfaces(action, config, dtype):
    _, action_config = expert_configs(config)
    hidden = action_config["hidden_dim"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        encoder = nn.Linear(config.action_dim, hidden).to(dtype)
        head = nn.Linear(hidden, config.action_dim).to(dtype)
        proprio = (nn.Linear(config.proprio_dim, config.text_dim).to(dtype)
                   if config.proprio_dim is not None else None)
    action.update({f"action_encoder.{k}": v for k, v in encoder.state_dict().items()})
    action.update({f"head.{k}": v for k, v in head.state_dict().items()})
    return proprio.state_dict() if proprio is not None else None


def _compact_independent_states(*states):
    """Drop unselected flat-storage tails and accidental physical-block aliases."""
    seen = set()
    result = []
    for state in states:
        if state is None:
            result.append(None)
            continue
        compact = {}
        for name, value in state.items():
            storage = value.untyped_storage()
            identity = (storage.data_ptr(), value.storage_offset(), tuple(value.shape), tuple(value.stride()))
            if storage.nbytes() != value.numel() * value.element_size() or identity in seen:
                value = value.clone(memory_format=torch.contiguous_format)
            seen.add(identity)
            compact[name] = value
        result.append(compact)
    return tuple(result)


def validate_module_state(module, state, label):
    """Check all components before a continuation changes any model weights."""
    expected = module.state_dict()
    if state is None or expected.keys() != state.keys():
        raise ValueError(f"{label} checkpoint keys do not match")
    for name, tensor in expected.items():
        if not isinstance(state[name], torch.Tensor) or tensor.shape != state[name].shape:
            raise ValueError(f"{label}.{name} checkpoint shape does not match")


def stage2_inference_config(payload, *, variant):
    config = ModelConfig(**payload["model_config"])
    if payload["loop_config"].get("injection", "none") != "none":
        raise ValueError("This stage 2 policy predates pure recurrence. Use its original code for inference.")
    expected_dim = 14 if variant == "robotwin" else 10
    if (config.variant != variant or config.tiny or not config.matches_layout(payload["loop_config"])
            or (config.action_dim, config.proprio_dim) != (expected_dim, expected_dim)):
        raise ValueError(f"Expected a full-size {variant} stage 2 policy with {expected_dim}-D interfaces")
    return config


def stage2_inference_mot(payload, video, action, *, variant):
    """Build the training MoT inside a benchmark's observation/action adapter."""
    config = stage2_inference_config(payload, variant=variant)
    mot = LoopMoT(video, action, activation_checkpointing=False, layers=config.loop_layers)
    if variant == "robotwin":
        mot.inference_depths = (1, 2, 3, 4, 6)
    return mot


def build_model(config=None, *, video_checkpoint=None, init_checkpoint=None, init_format="loop",
                reset_robot_interfaces=False, device="cpu", dtype=torch.bfloat16):
    """Construct before the optimizer; reset interfaces explicitly for a new robot."""
    config = config or ModelConfig()
    if not isinstance(config, ModelConfig):
        raise TypeError("config must be a ModelConfig")
    if init_format == "fastwam_30":
        init_format = "wan_30"
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Use float32 for CPU checks or bfloat16 for the verified training configuration")
    if video_checkpoint is not None and (init_checkpoint is not None or reset_robot_interfaces):
        raise ValueError("Stage 2 initializes the video branch only")
    if init_checkpoint is not None and config.variant == "libero-plus":
        raise ValueError("For LIBERO-Plus use a stage 1 checkpoint or load a full policy for continuation")
    vc, ac = expert_configs(config)
    with torch.device("meta" if init_checkpoint is not None or video_checkpoint is not None else "cpu"):
        video = WanVideoDiT(**vc)
    with torch.device("meta" if init_checkpoint is not None else "cpu"):
        action = ActionDiT(**ac)
        mot = LoopMoT(video, action, config.activation_checkpointing, layers=config.loop_layers)
    model = LoopedWAM(video, action, mot, config)
    if video_checkpoint is not None:
        payload = read_checkpoint(video_checkpoint)
        if payload.get("format") != VIDEO_BACKBONE_FORMAT:
            raise ValueError("Stage 2 requires a video backbone exported by stage 1")
        if "video_injection" in payload or payload.get("loop_config", {}).get("injection", "none") != "none":
            raise ValueError("This stage 1 backbone was trained with pre-loop injection. Distill a new backbone for pure recurrence.")
        if not config.matches_layout(payload.get("loop_config")) or payload.get("tiny") != config.tiny:
            raise ValueError("Stage 1 and stage 2 must use the same variant, backbone width, and loop layer counts")
        video.load_state_dict(payload["video"], strict=True, assign=True)
        model.initialization_report = dict(
            source=Path(video_checkpoint).name, format=VIDEO_BACKBONE_FORMAT,
            source_step=payload["step"], action_initialization="random")
    if init_checkpoint is not None:
        payload = read_checkpoint(init_checkpoint)
        video_state, action_state, proprio_state = checkpoint_states(payload, init_format, config)
        if reset_robot_interfaces:
            proprio_state = _reset_interfaces(action_state, config, dtype)
        video_state, action_state, proprio_state = _compact_independent_states(
            video_state, action_state, proprio_state)
        video.load_state_dict(video_state, strict=True, assign=True)
        try:
            action.load_state_dict(action_state, strict=True, assign=True)
            if model.proprio_encoder is not None:
                if proprio_state is None:
                    raise ValueError("Source has no proprio encoder")
                model.proprio_encoder.load_state_dict(proprio_state, strict=True, assign=True)
            elif proprio_state is not None and not reset_robot_interfaces:
                raise ValueError("Source uses proprioception; explicitly reset interfaces to disable it")
        except (RuntimeError, ValueError) as exc:
            raise ValueError("Robot interface or model width mismatch. For a NEW robot use "
                             "reset_robot_interfaces=True; for continuation use matching dimensions.") from exc
        model.initialization_report = dict(
            source=Path(init_checkpoint).name, format=init_format, source_step=payload.get("step"),
            reset_robot_interfaces=reset_robot_interfaces,
            reset_action_keys=list(ROBOT_ACTION_KEYS) if reset_robot_interfaces else [],
            reset_proprio=reset_robot_interfaces,
            source_layers=list(config.teacher_layers) if init_format == "wan_30" else list(range(config.num_layers)))
    # RoPE tables are not state_dict buffers; recreate them outside the meta context.
    video.freqs = precompute_freqs_cis_3d(vc["attn_head_dim"])
    action.freqs = precompute_freqs_cis(ac["attn_head_dim"], end=1024)
    return model.to(device=device, dtype=dtype)

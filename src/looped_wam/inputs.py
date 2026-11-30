"""Tensor interface only: no dataset, camera layout, or robot normalization."""
import torch


def _tensor(sample, name):
    value = sample.get(name)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    return value


def _mask(sample, name, shape, device):
    value = sample.get(name)
    if value is None:
        return None
    if not isinstance(value, torch.Tensor) or value.dtype != torch.bool or tuple(value.shape) != shape:
        raise ValueError(f"{name} must be a bool tensor of shape {shape}; True means padding")
    return value.to(device=device, non_blocking=True)


def prepare_video_inputs(sample, *, text_dim, device, dtype):
    """Validate and move the shared two-stage video and text inputs."""
    latent = _tensor(sample, "encoded_latents")
    context = _tensor(sample, "context")
    context_mask = _tensor(sample, "context_mask")
    if latent.ndim != 5 or latent.shape[1] != 48 or latent.shape[0] < 1:
        raise ValueError("encoded_latents must have shape [B,48,T,H,W]")
    b, _, frames, height, width = latent.shape
    if not 2 <= frames <= 1024 or min(height, width) < 2 or height % 2 or width % 2:
        raise ValueError("Training needs observation + future latents, and even latent H/W")
    if max(height // 2, width // 2) > 1024:
        raise ValueError("Latent spatial size exceeds the RoPE range")
    if context.ndim != 3 or context.shape[0] != b or context.shape[1] < 1 or context.shape[2] != text_dim:
        raise ValueError(f"context must have shape [B,L,{text_dim}]")
    if context_mask.dtype != torch.bool or tuple(context_mask.shape) != tuple(context.shape[:2]):
        raise ValueError("context_mask must be bool [B,L]; True means a valid text token")
    if not all(x.is_floating_point() for x in (latent, context)):
        raise ValueError("Latents and text features must be floating point")
    kwargs = dict(device=device, dtype=dtype, non_blocking=True)
    image_mask = _mask(sample, "image_is_pad", (b, 1 + 4 * (frames - 1)), device)
    return (latent.to(**kwargs), context.to(**kwargs),
            context_mask.to(device=device, non_blocking=True), image_mask)


def prepare_batch(model, sample):
    """Prepare action and proprioception in addition to video and text."""
    latent, context, context_mask, image_mask = prepare_video_inputs(
        sample, text_dim=model.text_dim, device=model.device, dtype=model.torch_dtype)
    action = _tensor(sample, "action")
    b = latent.shape[0]
    if action.ndim != 3 or action.shape[0] != b or action.shape[2] != model.method_config.action_dim:
        raise ValueError("action must have shape [B,horizon,action_dim]")
    if not 1 <= action.shape[1] <= 1024:
        raise ValueError("Action horizon must be in 1..1024")
    if not action.is_floating_point():
        raise ValueError("Normalized actions must be floating point")
    kwargs = dict(device=model.device, dtype=model.torch_dtype, non_blocking=True)
    action = action.to(**kwargs)
    if model.proprio_encoder is not None:
        proprio = _tensor(sample, "proprio")
        if proprio.ndim == 3 and proprio.shape[1] == 1:
            proprio = proprio[:, 0]
        if tuple(proprio.shape) != (b, model.proprio_dim) or not proprio.is_floating_point():
            raise ValueError("proprio must be floating point [B,state_dim] or [B,1,state_dim], observation only")
        context, context_mask = model._append_proprio_to_context(
            context=context, context_mask=context_mask, proprio=proprio.to(**kwargs))
    action_mask = _mask(sample, "action_is_pad", (b, action.shape[1]), model.device)
    return dict(context=context, context_mask=context_mask, input_latents=latent,
                first_frame_latents=latent[:, :, :1], fuse_vae_embedding_in_latents=True,
                action=action, action_is_pad=action_mask, image_is_pad=image_mask)

"""Native shared-VAE views, explicit token coordinates and observation-only CVA.

The latent canvas is only a storage layout. Each view passes through the VAE
independently; the 2x2 DiT patches never cross a view boundary.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from looped_wam.transformer.mot import MoT


@dataclass(frozen=True)
class RoboTwinLayout:
    name = "robotwin"
    cameras = ("head", "left_wrist", "right_wrist")
    pixels = ((256, 320), (128, 160), (128, 160))
    latent_sizes = ((16, 20), (8, 10), (8, 10))
    token_grid = (12, 10)
    canvas_pixels = (384, 320)
    tokens_per_frame: int = 120

    def coordinates(self, frames, device="cpu"):
        if frames < 1:
            raise ValueError("At least one latent frame is required")
        yy, xx = torch.meshgrid(torch.arange(12, device=device),
                                torch.arange(10, device=device), indexing="ij")
        camera = torch.where(yy < 8, 0, torch.where(xx < 5, 1, 2))
        row = torch.where(yy < 8, yy, yy - 8)
        col = torch.where(camera == 2, xx - 5, xx)
        return dict(camera=camera.flatten().repeat(frames),
                    row=row.flatten().repeat(frames), col=col.flatten().repeat(frames),
                    time=torch.arange(frames, device=device).repeat_interleave(120))

    def observation_indices(self, frames, device="cpu"):
        return torch.where(self.coordinates(frames, device)["time"] == 0)[0]

    def video_mask(self, frames, device="cpu"):
        c = self.coordinates(frames, device)
        same_view = c["camera"][:, None] == c["camera"][None, :]
        # Original first-frame-causal policy, independently inside each view.
        legal_time = (c["time"][:, None] > 0) | (c["time"][None, :] == 0)
        return same_view & legal_time

    def joint_mask(self, frames, actions, device="cpu"):
        n = frames * self.tokens_per_frame
        mask = torch.zeros(n + actions, n + actions, dtype=torch.bool, device=device)
        mask[:n, :n] = self.video_mask(frames, device)
        mask[n:, n:] = True
        mask[n:, self.observation_indices(frames, device)] = True
        return mask

    def pack(self, views):
        if set(views) != set(self.cameras):
            raise ValueError(f"Expected ordered camera names {self.cameras}, got {tuple(views)}")
        ordered = [views[k] for k in self.cameras]
        for x, size in zip(ordered, self.latent_sizes):
            if x.ndim != 5 or tuple(x.shape[-2:]) != size:
                raise ValueError(f"Expected [B,C,T,{size[0]},{size[1]}], got {tuple(x.shape)}")
        if len({tuple(x.shape[:3]) for x in ordered}) != 1:
            raise ValueError("Camera latents must have the same batch/channel/time dimensions")
        return torch.cat((ordered[0], torch.cat(ordered[1:], dim=-1)), dim=-2)

    def unpack(self, packed):
        if tuple(packed.shape[-2:]) != (24, 20):
            raise ValueError("Packed native latents must be 24x20")
        return dict(head=packed[..., :16, :], left_wrist=packed[..., 16:, :10],
                    right_wrist=packed[..., 16:, 10:])


LAYOUT = RoboTwinLayout()


@dataclass(frozen=True)
class LiberoLayout(RoboTwinLayout):
    name = "libero"
    cameras = ("image", "wrist_image")
    pixels = ((224, 224), (224, 224))
    latent_sizes = ((14, 14), (14, 14))
    token_grid = (7, 14)
    canvas_pixels = (224, 448)
    tokens_per_frame: int = 98

    def coordinates(self, frames, device="cpu"):
        if frames < 1:
            raise ValueError("At least one latent frame is required")
        yy, xx = torch.meshgrid(torch.arange(7, device=device),
                                torch.arange(14, device=device), indexing="ij")
        return dict(camera=(xx // 7).flatten().repeat(frames),
                    row=yy.flatten().repeat(frames), col=(xx % 7).flatten().repeat(frames),
                    time=torch.arange(frames, device=device).repeat_interleave(98))

    def pack(self, views):
        if set(views) != set(self.cameras):
            raise ValueError(f"Expected LIBERO cameras {self.cameras}")
        ordered = [views[k] for k in self.cameras]
        if any(x.ndim != 5 or tuple(x.shape[-2:]) != (14, 14) for x in ordered):
            raise ValueError("LIBERO camera latents must be [B,C,T,14,14]")
        if ordered[0].shape != ordered[1].shape:
            raise ValueError("LIBERO camera latent shapes differ")
        return torch.cat(ordered, dim=-1)

    def unpack(self, packed):
        if tuple(packed.shape[-2:]) != (14, 28):
            raise ValueError("Packed LIBERO latents must be 14x28")
        return dict(image=packed[..., :14], wrist_image=packed[..., 14:])


def get_layout(name="robotwin"):
    if name == "robotwin":
        return LAYOUT
    if name == "libero":
        return LiberoLayout()
    raise ValueError(f"Unknown native layout: {name}")


class NativeViewEmbedding(nn.Module):
    def __init__(self, hidden_dim, layout=LAYOUT):
        super().__init__()
        self.layout = layout
        self.camera = nn.Embedding(len(layout.cameras), hidden_dim)
        nn.init.normal_(self.camera.weight, std=0.02)

    def add_to_grid(self, grid):
        b, d, f, h, w = grid.shape
        if (h, w) != self.layout.token_grid:
            raise ValueError(f"Native token grid must be {self.layout.token_grid}, got {h}x{w}")
        ids = self.layout.coordinates(f, grid.device)["camera"]
        emb = self.camera(ids).reshape(f, h, w, d).permute(3, 0, 1, 2)
        return grid + emb.to(grid.dtype).unsqueeze(0)

    def local_freqs(self, frequencies, frames, height, width):
        if (height, width) != self.layout.token_grid:
            raise ValueError("Native RoPE grid does not match the selected layout")
        c = self.layout.coordinates(frames, frequencies[0].device)
        return torch.cat((frequencies[0][c["time"]], frequencies[1][c["row"]],
                          frequencies[2][c["col"]]), dim=-1).unsqueeze(1)


class ObservationCrossView(nn.Module):
    """Zero-gated residual BEFORE Q/K/V; reads synchronized current views only."""
    def __init__(self, hidden_dim, inner_dim=256, heads=8, layout=LAYOUT):
        super().__init__()
        self.layout = layout
        if inner_dim % heads:
            raise ValueError("Cross-view inner dimension must be divisible by head count")
        self.heads = heads
        self.norm = nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, inner_dim * 3, bias=False)
        self.output = nn.Linear(inner_dim, hidden_dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, tokens):
        if tokens.shape[1] % self.layout.tokens_per_frame:
            raise ValueError("Video sequence is not a whole native frame")
        frames = tokens.shape[1] // self.layout.tokens_per_frame
        indices = self.layout.observation_indices(frames, tokens.device)
        current = tokens.index_select(1, indices)
        b, n, _ = current.shape
        q, k, v = self.qkv(self.norm(current)).chunk(3, dim=-1)
        def split(x):
            return x.reshape(b, n, self.heads, -1).transpose(1, 2)
        cameras = self.layout.coordinates(1, tokens.device)["camera"]
        other_view = cameras[:, None] != cameras[None, :]
        mixed = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=other_view)
        mixed = mixed.transpose(1, 2).reshape(b, n, -1)
        residual = self.output(mixed) * self.gate.tanh().to(tokens.dtype)
        return tokens.index_add(1, indices, residual)


class NativeMoT(MoT):
    """Factorize legal attention to use the exact same current path at training/inference.

    Joint video/action SDPA with hundreds of masked future keys can select a
    different BF16 kernel from action-only SDPA. Partitioning the queries/keys
    also prevents future activations from ever entering the observation path.
    """
    def forward_joint_core(self, video_tokens, action_tokens, video_freqs, action_freqs,
                           video_t_mod, action_t_mod, video_context, video_context_mask,
                           action_context, action_context_mask, attention_mask):
        n = self.mixtures["video"].native_views.layout.tokens_per_frame
        total = video_tokens.shape[1]
        if total % n:
            raise ValueError("Native MoT needs complete observation/future frames")
        current, future = video_tokens[:, :n], video_tokens[:, n:]
        action = action_tokens
        obs_mask = attention_mask[:n, :n]
        # Same [current observation + action] keys used by cached inference.
        action_mask = torch.cat((attention_mask[total:, :n], attention_mask[total:, total:]), dim=1)
        for i in range(self.num_layers):
            vb, ab = self.mixtures["video"].blocks[i], self.mixtures["action"].blocks[i]
            co = self._build_expert_attention_io(self.mixtures["video"], vb, current,
                                                video_freqs[:n], video_t_mod[:, :n])
            ac = self._build_expert_attention_io(self.mixtures["action"], ab, action,
                                                action_freqs, action_t_mod)
            obs_mixed = self._mixed_attention(co[0], co[1], co[2], obs_mask)
            action_mixed = self._mixed_attention(ac[0], torch.cat((co[1], ac[1]), dim=1),
                                                  torch.cat((co[2], ac[2]), dim=1), action_mask)
            if future.shape[1]:
                fu = self._build_expert_attention_io(self.mixtures["video"], vb, future,
                    video_freqs[n:], video_t_mod[:, n:], apply_native_cross_view=False)
                future_mixed = self._mixed_attention(fu[0], torch.cat((co[1], fu[1]), dim=1),
                    torch.cat((co[2], fu[2]), dim=1), attention_mask[n:total, :total])
                future = self._apply_expert_post_block_tensor(
                    vb, fu[3], future_mixed, *fu[4:8], video_context, video_context_mask[:, n:])
            current = self._apply_expert_post_block_tensor(
                vb, co[3], obs_mixed, *co[4:8], video_context, video_context_mask[:, :n])
            action = self._apply_expert_post_block_tensor(
                ab, ac[3], action_mixed, *ac[4:8], action_context, action_context_mask)
        return torch.cat((current, future), dim=1), action


def configure_native_multiview(model, config):
    config = dict(config)
    layout = get_layout(config.get("layout", "robotwin"))
    variant = config.get("variant", "b0").lower()
    if variant not in ("b0", "b1"):
        raise ValueError("Native variant must be b0 or b1")
    if model.geometry is not None:
        raise ValueError("B experiments do not use VGGT")
    v = model.video_expert
    if v.action_conditioned:
        raise ValueError("B experiments use the original unconditioned video expert")
    if tuple(v.patch_size) != (1, 2, 2) or not v.fuse_vae_embedding_in_latents:
        raise ValueError("Native experiments require Wan 1x2x2 patches and clean first observation")
    layers = list(config.get("cross_view_layers", [4, 9, 14, 19, 24, 29])) if variant == "b1" else []
    if len(set(layers)) != len(layers) or any(i < 0 or i >= len(v.blocks) for i in layers):
        raise ValueError(f"Invalid cross-view layer indices: {layers}")
    param = next(v.parameters())
    v.native_views = NativeViewEmbedding(v.hidden_dim, layout).to(device=param.device, dtype=param.dtype)
    inner = int(config.get("inner_dim", 256))
    heads = int(config.get("heads", 8))
    for i in layers:
        v.blocks[i].native_cross_view = ObservationCrossView(v.hidden_dim, inner, heads, layout).to(
            device=param.device, dtype=param.dtype)
    model.mot = NativeMoT({"video": v, "action": model.action_expert})
    model.dit = model.mot
    model.native_config = dict(schema=2, variant=variant, cameras=list(layout.cameras),
                               pixels=[list(s) for s in layout.pixels], tokens_per_frame=layout.tokens_per_frame,
                               cross_view_layers=layers, inner_dim=inner, heads=heads,
                               position="independent_view_rope", injection="before_qkv",
                               attention="factorized_observation_future_action")
    if layout.name != "robotwin":
        model.native_config["layout"] = layout.name


@torch.no_grad()
def encode_native_views(model, views):
    layout = model.video_expert.native_views.layout
    if set(views) != set(layout.cameras):
        raise ValueError(f"Native VAE needs {layout.cameras}")
    latents = {}
    for name, size in zip(layout.cameras, layout.pixels):
        x = views[name]
        if x.ndim != 5 or x.shape[1] != 3 or tuple(x.shape[-2:]) != size or x.shape[2] % 4 != 1:
            raise ValueError(f"Invalid {name} video shape: {tuple(x.shape)}")
        latents[name] = model.vae.model.encode(
            x.to(device=model.device, dtype=model.torch_dtype), model.vae.scale).clone()
    return layout.pack(latents)


def split_rgb_canvas(video, layout=LAYOUT):
    """Compatibility transport only; split BEFORE any VAE or spatial convolution."""
    if layout.name == "libero":
        if video.ndim != 5 or tuple(video.shape[-2:]) != layout.canvas_pixels:
            raise ValueError("LIBERO RGB canvas must be [B,3,T,224,448]")
        return dict(image=video[..., :224], wrist_image=video[..., 224:])
    if video.ndim != 5 or tuple(video.shape[-2:]) != (384, 320):
        raise ValueError("Compatibility RGB canvas must be [B,3,T,384,320]")
    return dict(head=video[..., :256, :], left_wrist=video[..., 256:, :160],
                right_wrist=video[..., 256:, 160:])

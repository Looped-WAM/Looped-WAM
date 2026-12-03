"""Frozen Wan2.2 encoders shared by native LeRobot training and offline encoding."""

import hashlib

import torch


class FrozenSampleEncoder:
    def __init__(self, wan_root, tokenizer, *, device, zero_padding_visible=False, text_cache=None):
        from looped_wam.wan.models.wan22.helpers.state_dict_converters import wan_video_vae_state_dict_converter
        from looped_wam.wan.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder
        from looped_wam.wan.models.wan22.wan_video_vae import WanVideoVAE38

        self.device = torch.device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        self.zero_padding_visible = zero_padding_visible
        self.text_cache = text_cache

        def load_weights(name):
            return torch.load(wan_root / name, map_location="cpu", mmap=True, weights_only=True)

        self.vae = WanVideoVAE38()
        self.vae.load_state_dict(wan_video_vae_state_dict_converter(load_weights("Wan2.2_VAE.pth")),
                                 strict=True, assign=True)
        self.vae.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        if self.text_cache is not None:
            return
        with torch.device("meta"):
            self.text = WanTextEncoder()
        self.text.load_state_dict(load_weights("models_t5_umt5-xxl-enc-bf16.pth"), strict=True, assign=True)
        self.text.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        self.tokenizer = HuggingfaceTokenizer(
            str(tokenizer or wan_root / "google/umt5-xxl"), seq_len=128,
            clean="whitespace", local_files_only=True)

    @torch.no_grad()
    def __call__(self, batch):
        video = batch["video"]
        prompts = batch["prompt"]
        if (video.ndim != 5 or video.shape[1] != 3 or video.shape[2] < 5
                or (video.shape[2] - 1) % 4 or min(video.shape[-2:]) < 32
                or any(dimension % 32 for dimension in video.shape[-2:])
                or (video.dtype != torch.uint8 and not video.is_floating_point())):
            raise ValueError("Expected RGB [B,3,1+4k,H,W] with H/W multiples of 32")
        if len(prompts) != video.shape[0] or not all(isinstance(p, str) and p.strip() for p in prompts):
            raise ValueError("Each video needs a nonempty prompt")
        if video.dtype == torch.uint8:
            pixels = video.to(device=self.device, dtype=torch.float32, non_blocking=True) / 127.5 - 1.0
        else:
            pixels = video.to(self.device, non_blocking=True)
        latents = self.vae.model.encode(pixels.to(self.dtype), self.vae.scale)
        unique = list(dict.fromkeys(prompts))
        positions = {prompt: index for index, prompt in enumerate(unique)}
        if self.text_cache is None:
            ids, valid = self.tokenizer(unique, return_mask=True, add_special_tokens=True)
            valid = valid.to(device=self.device, dtype=torch.bool)
            context = self.text(ids.to(self.device), valid)
        else:
            entries = []
            for prompt in unique:
                digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                path = self.text_cache / f"{digest}.t5_len128.wan22ti2v5b.pt"
                entry = torch.load(path, map_location="cpu", weights_only=True)
                if entry["context"].shape != (128, 4096) or entry["mask"].shape != (128,):
                    raise ValueError(f"Invalid Fast-WAM text cache shapes in {path}")
                entries.append(entry)
            context = torch.stack([entry["context"] for entry in entries]).to(self.device, self.dtype)
            valid = torch.stack([entry["mask"] for entry in entries]).to(self.device, torch.bool)
        context = context.masked_fill(~valid.unsqueeze(-1), 0)
        order = torch.tensor([positions[prompt] for prompt in prompts], device=self.device)
        context, valid = context.index_select(0, order), valid.index_select(0, order)
        payload = {key: value for key, value in batch.items() if key not in {"video", "prompt"}}
        payload.update(encoded_latents=latents, context=context,
                       context_mask=torch.ones_like(valid) if self.zero_padding_visible else valid)
        return payload

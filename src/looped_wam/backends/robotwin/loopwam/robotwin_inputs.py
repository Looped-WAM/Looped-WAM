"""Frozen PolicyModel encoders for raw RoboTwin training batches."""

from collections import OrderedDict

import torch

from looped_wam.wan.models.wan22.helpers.state_dict_converters import wan_video_vae_state_dict_converter
from looped_wam.wan.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder
from looped_wam.wan.models.wan22.wan_video_vae import WanVideoVAE38


class RoboTwinEncoders:
    def __init__(self, vae_path, text_path, tokenizer_path, device, *, vae_mode="eager",
                 vae_batch=16, text_cache_size=256):
        self.device = torch.device(device)
        self.vae_batch = vae_batch
        self.text_cache_size = text_cache_size
        self.text_cache = OrderedDict()

        vae = WanVideoVAE38()
        weights = torch.load(vae_path, map_location="cpu", weights_only=True, mmap=True)
        vae.load_state_dict(wan_video_vae_state_dict_converter(weights), strict=True, assign=True)
        self.vae = vae.to(device=self.device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.encode_video = self.vae.model.encode
        if vae_mode == "cudagraphs":
            self.encode_video = torch.compile(self.encode_video, backend="cudagraphs", fullgraph=True)

        with torch.device("meta"):
            text_encoder = WanTextEncoder()
        weights = torch.load(text_path, map_location="cpu", weights_only=True, mmap=True)
        text_encoder.load_state_dict(weights, strict=True, assign=True)
        self.text_encoder = text_encoder.to(device=self.device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.tokenizer = HuggingfaceTokenizer(
            name=tokenizer_path, seq_len=128, clean="whitespace", local_files_only=True)

    @torch.no_grad()
    def __call__(self, batch, *, video_done=None):
        video = batch.pop("video").to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
        # Clone captured outputs before replaying the graph for the next microbatch.
        batch["encoded_latents"] = torch.cat([
            self.encode_video(chunk, self.vae.scale).clone() for chunk in video.split(self.vae_batch)
        ])
        if video_done is not None:
            video_done.record()
        prompts = batch.pop("prompt")
        misses = list(dict.fromkeys(prompt for prompt in prompts if prompt not in self.text_cache))
        if misses:
            ids, mask = self.tokenizer(misses, return_mask=True, add_special_tokens=True)
            ids = ids.to(self.device, non_blocking=True)
            mask = mask.to(self.device, dtype=torch.bool, non_blocking=True)
            features = self.text_encoder(ids, mask).masked_fill_(~mask.unsqueeze(-1), 0)
            self.text_cache.update(zip(misses, features.unbind()))
        for prompt in prompts:
            self.text_cache.move_to_end(prompt)
        batch["context"] = torch.stack([self.text_cache[prompt] for prompt in prompts])
        while len(self.text_cache) > self.text_cache_size:
            self.text_cache.popitem(last=False)
        batch["context_mask"] = torch.ones(
            len(prompts), 128, dtype=torch.bool, device=self.device)
        batch["proprio"] = batch["proprio"][:, :1]
        return batch

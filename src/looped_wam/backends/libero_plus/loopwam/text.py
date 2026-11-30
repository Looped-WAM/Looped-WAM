"""Reuse frozen LIBERO prompts and encode unseen instructions on demand."""

from hashlib import sha256
import os

import torch


class PlusText:
    def __init__(self, contract, cache, wan, device="cuda"):
        self.original = contract.text
        self.prompts = contract.prompts
        self.encoder = None
        self.cache = cache
        self.wan = wan
        self.device = torch.device(device)
        self.cache.mkdir(parents=True, exist_ok=True)

    def __call__(self, prompt):
        if prompt in self.prompts:
            return self.original(prompt)
        path = self.cache / (sha256(prompt.encode()).hexdigest() + ".pt")
        if path.exists():
            record = torch.load(path, map_location="cpu", weights_only=True)
            if record["prompt"] != prompt:
                raise ValueError(f"Unexpected prompt in {path}")
            return record["context"], record["context_mask"]
        if self.encoder is None:
            self._load_encoder()

        self.encoder.to(self.device, dtype=torch.bfloat16)
        try:
            with torch.inference_mode():
                ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
                mask = mask.to(self.device, dtype=torch.bool)
                output = self.encoder(ids.to(self.device), mask)
                output[:, mask.sum().item():] = 0
                context, context_mask = output[0].cpu(), mask[0].cpu()
        finally:
            self.encoder.to("cpu")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            torch.save(dict(prompt=prompt, context=context, context_mask=context_mask), temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return context, context_mask

    def _load_encoder(self):
        from looped_wam.wan.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder

        with torch.device("meta"):
            encoder = WanTextEncoder()
        weights = torch.load(self.wan / "models_t5_umt5-xxl-enc-bf16.pth",
                             map_location="cpu", mmap=True, weights_only=True)
        encoder.load_state_dict(weights, assign=True, strict=True)
        tokenizer = HuggingfaceTokenizer(str(self.wan / "google/umt5-xxl"), seq_len=128,
                                         clean="whitespace", local_files_only=True)
        self.tokenizer = tokenizer
        self.encoder = encoder.eval().requires_grad_(False)

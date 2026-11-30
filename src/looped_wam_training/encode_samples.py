"""Cache frozen Wan VAE latents and UMT5 context for Looped-WAM training."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True, help="Directory of raw .pt sample dictionaries")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wan-root", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-mask", choices=("tokenizer", "zero-padded"), default="tokenizer")
    args = parser.parse_args()
    files = sorted(args.samples.glob("*.pt"))
    if not files:
        parser.error("No .pt input samples found")

    import torch

    from looped_wam_training.data.encoding import FrozenSampleEncoder

    encoder = FrozenSampleEncoder(args.wan_root, args.tokenizer, device=args.device,
                                  zero_padding_visible=args.text_mask == "zero-padded")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for path in files:
        sample = torch.load(path, map_location="cpu", weights_only=True)
        video, prompt = sample.pop("video"), sample.pop("prompt")
        if video.dtype != torch.uint8 or video.ndim != 4:
            raise ValueError(f"{path.name}: expected uint8 RGB [3,1+4k,H,W]")
        encoded = encoder(dict(video=video.unsqueeze(0), prompt=[prompt]))
        sample.update({name: value[0].cpu() for name, value in encoded.items()})
        torch.save(sample, args.output_dir / path.name)
    print(f"Encoded {len(files)} samples in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

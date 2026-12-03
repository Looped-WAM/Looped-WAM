"""Stage 2: jointly train the distilled video backbone and a fresh Action Expert."""
import argparse
from pathlib import Path


def main(argv=None):
    from looped_wam.profiles import parse_profile
    from looped_wam_training.training import add_training_arguments, train

    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument("--video-backbone", type=Path)
    parser.add_argument("--action-dim", type=int)
    parser.add_argument("--proprio-dim", type=int)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps", type=int, help="Override the optimizer step count")
    args = parse_profile(parser, "stage2", argv)
    if args.video_backbone is None and not args.tiny:
        parser.error("--video-backbone is required and must be a stage 1 export")

    from looped_wam import ModelConfig, build_model

    action_dim, proprio_dim = (14, 14) if args.variant == "robotwin" else (7, 8)
    config = ModelConfig(
        action_dim=action_dim if args.action_dim is None else args.action_dim,
        proprio_dim=proprio_dim if args.proprio_dim is None else args.proprio_dim,
        variant=args.variant, tiny=args.tiny, activation_checkpointing=args.activation_checkpointing,
        pre_loop_layers=args.pre_loop_layers, in_loop_layers=args.in_loop_layers,
        post_loop_layers=args.post_loop_layers)

    def build(device, dtype):
        return build_model(config, video_checkpoint=args.video_backbone, device=device, dtype=dtype)

    train(args, build, checkpoint_prefix="policy", weight_decay=0.001,
          max_steps=args.steps, epochs=args.epochs)


if __name__ == "__main__":
    main()

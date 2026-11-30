"""Stage 1: distill the Looped-WAM video backbone from a frozen Wan2.2-TI2V-5B."""
import argparse
import math
from pathlib import Path


def main(argv=None):
    from looped_wam.profiles import parse_profile
    from looped_wam_training.training import add_training_arguments, train

    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument("--teacher", type=Path, help="Wan2.2-TI2V-5B checkout, shard index, or weight file")
    parser.add_argument("--teacher-device", help="Device for the frozen teacher in single-process training")
    parser.add_argument("--steps", type=int, default=80_000, help="Number of optimizer steps (default: 80000)")
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parse_profile(parser, "stage1", argv)
    if args.teacher is None and not args.tiny:
        parser.error("--teacher is required")
    if args.teacher_device is not None and args.deepspeed:
        parser.error("--teacher-device requires single-process training")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be positive and finite")

    from looped_wam import ModelConfig
    from looped_wam_training.distillation import build_distiller

    config = ModelConfig(
        variant=args.variant, tiny=args.tiny, activation_checkpointing=args.activation_checkpointing,
        pre_loop_layers=args.pre_loop_layers, in_loop_layers=args.in_loop_layers,
        post_loop_layers=args.post_loop_layers)

    def build(device, dtype):
        return build_distiller(config, teacher_path=args.teacher, temperature=args.temperature,
                               device=device, dtype=dtype, teacher_device=args.teacher_device)

    train(args, build, checkpoint_prefix="video-backbone", weight_decay=0.001, max_steps=args.steps)


if __name__ == "__main__":
    main()

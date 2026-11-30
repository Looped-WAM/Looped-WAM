"""Run Looped-WAM on a single RoboTwin or LIBERO observation NPZ."""
import argparse
from pathlib import Path

from looped_wam.profiles import RESOURCE_DIR, parse_profile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", nargs="?", choices=("robotwin", "libero"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--gate-checkpoint", type=Path)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--loops", type=int, choices=(1, 2, 3, 4), default=4)
    p.add_argument("--nfe", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wan-root", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--cache-root", type=Path)
    p.add_argument("--dataset-stats", type=Path, help="Use the same normalization stats as training")
    p.add_argument("--libero-input-source", choices=("libero", "dataset"), default="libero")
    p.add_argument("--inference", choices=("baseline", "fast"), default="baseline",
                   help="Fixed loop. baseline is the original path; fast turns on every optimization")
    args = parse_profile(p, "inference")
    if args.task is None:
        p.error("Choose a task with --task or the positional task")
    if args.output.suffix != ".npz" or args.nfe < 1:
        p.error("Use an .npz output and positive NFE")
    if args.gate_checkpoint and args.loops != 4:
        p.error("The published Gate uses a four-loop bound")
    if args.gate_checkpoint and args.inference != "baseline":
        p.error("The gate changes loop depth per step, so it stays on the original path")
    if args.output.exists():
        raise FileExistsError(args.output)
    import numpy as np

    with np.load(args.input, allow_pickle=False) as data:
        if args.task == "robotwin":
            if args.wan_root is None or args.tokenizer is None:
                p.error("RoboTwin requires --wan-root and --tokenizer")
            from looped_wam.backends.robotwin.loopwam.robotwin_inference import CAMERAS, RoboTwinLoopPolicy

            policy_type, extra = RoboTwinLoopPolicy, dict(inference=args.inference)
            if args.gate_checkpoint:
                from looped_wam_gate.eval_policy import AdaptiveRoboTwinPolicy

                policy_type = AdaptiveRoboTwinPolicy
                extra = dict(gate_checkpoint=str(args.gate_checkpoint), path="kvcache",
                             inference="baseline")
            state = np.asarray(data["state"], dtype=np.float32)
            if state.shape != (14,) or not np.isfinite(state).all():
                raise ValueError("Expected one finite 14-D RoboTwin state")
            policy = policy_type(str(args.checkpoint), vae=str(args.wan_root / "Wan2.2_VAE.pth"),
                text=str(args.wan_root / "models_t5_umt5-xxl-enc-bf16.pth"), tokenizer=str(args.tokenizer),
                dataset_stats=str(args.dataset_stats or RESOURCE_DIR / "robotwin_dataset_stats.json"), device=args.device,
                text_device="cpu", loops=args.loops, nfe=args.nfe, **extra)
            result = dict(action=policy.predict({key: data[key] for key in CAMERAS},
                                                state, args.prompt, seed=args.seed))
            if args.gate_checkpoint:
                result["action_loops"] = np.asarray(policy.last_loop_stats)
        else:
            if args.cache_root is None:
                p.error("LIBERO requires --cache-root")
            from looped_wam.backends.libero_plus.loopwam.inference import create_policy
            from looped_wam.backends.libero_plus.loopwam.libero_io import observation_state10

            if args.libero_input_source == "libero":
                main_image, wrist = data["agentview_image"], data["robot0_eye_in_hand_image"]
                state = observation_state10(data)
            else:
                main_image, wrist, state = (data[key] for key in ("main_image", "wrist_image", "state10"))
            policy = create_policy(args.checkpoint, args.cache_root, device=args.device,
                                   loops=args.loops, nfe=args.nfe, seed=args.seed,
                                   inference=args.inference, gate_checkpoint=args.gate_checkpoint,
                                   stats_path=args.dataset_stats)
            result = policy.predict(main_image, wrist, state, args.prompt,
                                    source=args.libero_input_source, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, **result)


if __name__ == "__main__":
    main()

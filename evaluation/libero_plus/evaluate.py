"""Run or inspect the full official 10,030-case LIBERO-Plus protocol."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from common import HERE, OFFICIAL_STEPS, POLICY_SEED, REVISION, selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--libero-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cache-root", type=Path, help="Recorded inference assets, including VAE and prompt cache")
    parser.add_argument("--wan-root", type=Path, help="T5 weights and local tokenizer for uncached prompts")
    parser.add_argument("--gate-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--loops", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--gpus", default="0", help="One process per listed GPU")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--index-start", type=int, default=0)
    parser.add_argument("--index-end", type=int)
    parser.add_argument("--flops", choices=("calib", "counter", "none"), default="calib")
    parser.add_argument("--inference", choices=("baseline", "fast"), default="baseline",
                        help="baseline is the original path. fast turns on every inference optimization")
    parser.add_argument("--check", action="store_true", help="Print the frozen evaluation protocol")
    args = parser.parse_args()
    count = len(selection()["jobs"])
    if args.check:
        print(json.dumps(dict(cases=count,
                              benchmark_revision=REVISION, horizons=OFFICIAL_STEPS, settle_steps=10), indent=2))
        return
    for name in ("libero_root", "checkpoint", "cache_root", "wan_root", "output_dir"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")
    if args.mode == "adaptive" and (args.gate_checkpoint is None or args.loops != 4):
        parser.error("Adaptive mode requires a Gate checkpoint and a four-loop bound")
    if args.mode == "fixed" and args.gate_checkpoint is not None:
        parser.error("Gate checkpoint is for adaptive mode")
    if args.mode == "adaptive" and args.inference != "baseline":
        parser.error("Adaptive exit keeps the per-step path. --inference fast is only for --mode fixed")
    end = count if args.index_end is None else args.index_end
    if not 0 <= args.index_start < end <= count:
        parser.error("Invalid case interval")
    try:
        gpus = [int(v) for v in args.gpus.split(",")]
        if any(v < 0 for v in gpus) or len(set(gpus)) != len(gpus):
            raise ValueError
    except ValueError:
        parser.error("Use distinct nonnegative GPU numbers")
    repo = args.libero_root.resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"LIBERO-Plus revision {revision}; expected {REVISION}")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    gate = args.gate_checkpoint.resolve(strict=True) if args.gate_checkpoint else None
    cache = args.cache_root.resolve(strict=True)
    wan = args.wan_root.resolve(strict=True)
    identity = dict(mode=args.mode, loops=args.loops, revision=revision,
                    checkpoint=str(checkpoint), gate_checkpoint=str(gate) if gate else None,
                    cache_root=str(cache), wan_root=str(wan), flops=args.flops, smoke=args.smoke,
                    inference=args.inference)
    identity["policy_seed"] = POLICY_SEED
    manifest = output / "launch.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        previous.setdefault("inference", "baseline")
        if previous != identity:
            raise FileExistsError("Output contains a different evaluation configuration. Use a new output directory.")
    if not manifest.exists():
        manifest.write_text(json.dumps(identity, indent=2) + "\n")
    env = dict(os.environ, LOOPWAM_LIBERO_ROOT=str(repo), LOOPWAM_CHECKPOINT=str(checkpoint),
               LOOPWAM_LIBERO_ASSETS=str(cache),
               LOOPWAM_WAN_ROOT=str(wan), LOOPWAM_RUN_DIR=str(output),
               LOOPWAM_INFERENCE=args.inference, PYTHONDONTWRITEBYTECODE="1")
    if gate:
        env["LOOPWAM_GATE"] = str(gate)
    worker = HERE / f"worker_{args.mode}.py"
    if args.smoke:
        gpus = gpus[:1]
    processes = []
    try:
        for rank, gpu in enumerate(gpus):
            argv = [sys.executable, "-B", str(worker), "--rank", str(rank), "--world", str(len(gpus)),
                    "--loops", str(args.loops), "--index-start", str(args.index_start), "--index-end", str(end)]
            if args.smoke:
                argv.append("--smoke")
            if args.mode == "adaptive":
                argv += ["--flops", args.flops]
            processes.append(subprocess.Popen(argv, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu))))
        codes = [p.wait() for p in processes]
        if any(codes):
            raise RuntimeError(f"LIBERO-Plus workers exited with {codes}")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()


if __name__ == "__main__":
    main()

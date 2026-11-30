"""Run a bundled RoboTwin fixed-loop or adaptive benchmark profile."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import yaml

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "src"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--scene", choices=("clean", "random"), default="clean")
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--wan-root", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True, help="Local UMT5 tokenizer path")
    parser.add_argument("--gate-checkpoint", type=Path)
    parser.add_argument("--dataset-stats", type=Path, help="Override published RoboTwin statistics")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--workers-per-gpu", type=int, choices=(1, 2), default=2)
    parser.add_argument("--port-base", type=int, default=28800)
    parser.add_argument("--task")
    parser.add_argument("--episode-num", type=int, help="Override the episode count per task")
    parser.add_argument("--inference", choices=("baseline", "fast"), default="baseline",
                        help="baseline is the original path. fast turns on every inference optimization")
    parser.add_argument("--check", action="store_true", help="Validate required files and print configuration")
    args = parser.parse_args()
    if args.episode_num is not None and args.episode_num < 1:
        parser.error("--episode-num must be positive")
    adaptive = args.mode == "adaptive"
    if adaptive and args.gate_checkpoint is None:
        parser.error("Adaptive mode requires --gate-checkpoint")
    if not adaptive and args.gate_checkpoint is not None:
        parser.error("--gate-checkpoint is for adaptive mode")
    if adaptive and args.inference != "baseline":
        parser.error("Adaptive exit keeps the per-step path. --inference fast is only for --mode fixed")
    cfg = HERE / "configs" / (f"gate_{args.scene}.yaml" if adaptive else "eval_k2.yml")
    config = yaml.safe_load(cfg.read_text())
    output = args.output_dir.resolve()
    simulator = args.robotwin_root.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    wan = args.wan_root.resolve(strict=True)
    tokenizer = Path(args.tokenizer).resolve(strict=True)
    stats = (args.dataset_stats or SOURCE / "looped_wam/resources/robotwin_dataset_stats.json").resolve(strict=True)
    tasks = HERE / "configs/tasks_all.txt"
    try:
        gpu_ids = [int(gpu) for gpu in args.gpus.split(",")]
        if any(gpu < 0 for gpu in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
            raise ValueError
    except ValueError:
        parser.error("--gpus must list distinct nonnegative GPU numbers")
    config.update(
        robotwin_root=str(simulator), ckpt_setting=str(checkpoint), checkpoint_path=str(checkpoint),
        wan_path=str(wan), tasks_file=str(tasks), gpu_ids=gpu_ids,
        task_config="demo_clean" if args.scene == "clean" else "demo_randomized",
        vae_path=str((wan / "Wan2.2_VAE.pth").resolve(strict=True)),
        text_path=str((wan / "models_t5_umt5-xxl-enc-bf16.pth").resolve(strict=True)),
        tokenizer_path=str(tokenizer), evaluation_python=sys.executable,
        dataset_stats_path=str(stats),
        prof_dir=str(output), model_server_port_base=args.port_base,
    )
    if "paired_protocol" in config:
        paired = HERE / "protocol" / f"paired_{args.scene}_100"
        config["paired_protocol"]["directory"] = str(paired)
        if args.episode_num is not None:
            config["paired_protocol"]["allow_reference_prefix"] = True
    if adaptive:
        config["gate_checkpoint"] = str(args.gate_checkpoint.resolve(strict=True))
        worker = HERE / "gated/evaluate_worker.py"
    else:
        config.update(workers_per_gpu=args.workers_per_gpu,
                      policy_module_path=str(HERE / "reference/loopwam_policy.py"),
                      inference=args.inference)
        worker = HERE / "eval/evaluate_worker.py"
    if args.task and args.task not in tasks.read_text().split():
        parser.error("Unknown task in the benchmark task list")
    required = (simulator / "script/eval_policy.py", simulator / "task_config/_eval_step_limit.yml")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    rendered = yaml.safe_dump(config, sort_keys=False)
    if args.check:
        print(rendered, end="")
        return
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "launch.yaml"
    if config_path.exists() and config_path.read_text() != rendered:
        raise FileExistsError("Output contains a different launch configuration")
    if not config_path.exists():
        config_path.write_text(rendered)
    roots = {SOURCE, output, simulator, checkpoint.parent, wan, tokenizer, stats, Path(config["text_path"]).parent,
             Path(config["vae_path"]).parent}
    if adaptive:
        roots.add(Path(config["gate_checkpoint"]).parent)
    python_path = os.pathsep.join(filter(None, (str(SOURCE), os.environ.get("PYTHONPATH"))))
    env = dict(os.environ, LOOPWAM_IO_ROOTS=os.pathsep.join(sorted(map(str, roots))), PYTHONPATH=python_path)
    command = [sys.executable, "-B", str(worker), "--config", str(config_path),
               "--gpus", args.gpus, "--output-dir", str(output)]
    if args.task:
        command += ["--task", args.task]
    if args.episode_num is not None:
        command += ["--episode-num", str(args.episode_num)]
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()

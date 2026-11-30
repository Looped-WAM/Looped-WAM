"""Evaluate a Looped-WAM LIBERO policy on official LIBERO-Pro assets."""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
SUITES = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
SUFFIX = {"original": "", "object": "_object", "spatial": "_swap",
          "language": "_lan", "task": "_task", "environment": "_env"}


def load_suite(root, base_suite, perturbation, task_id):
    import yaml

    sys.path.insert(0, str(ROOT))
    from evaluation.libero_plus.common import pin_libero

    root = root.resolve(strict=True)
    base = root / "libero/libero"
    if not (base / "benchmark/libero_suite_task_map.py").is_file():
        raise FileNotFoundError(f"Expected the official LIBERO-Pro checkout at {root}")
    with (base / "__init__.py").open() as source:
        if "LIBERO_CONFIG_PATH" not in source.read():
            raise RuntimeError("This LIBERO-Pro checkout does not support LIBERO_CONFIG_PATH")
    # Keep upstream setup separate from the user's normal LIBERO configuration.
    config_dir = Path(os.environ["LIBERO_CONFIG_PATH"])
    config_dir.mkdir(parents=True, exist_ok=True)
    paths = dict(benchmark_root=str(base), bddl_files=str(base / "bddl_files"),
                 init_states=str(base / "init_files"), assets=str(base / "assets"),
                 datasets=str(root / "datasets"))
    (config_dir / "config.yaml").write_text(yaml.safe_dump(paths))
    pin_libero(root)
    with redirect_stdout(sys.stderr):
        import libero.libero
        from libero.libero import benchmark

    if Path(libero.libero.__file__).resolve().parent != base:
        raise RuntimeError("LIBERO-Pro evaluation imported a different LIBERO checkout")
    name = base_suite + SUFFIX[perturbation]
    with redirect_stdout(sys.stderr):
        suite = benchmark.get_benchmark(name)()
    indices = range(suite.n_tasks) if task_id is None else [task_id]
    cases = []
    for index in indices:
        if not 0 <= index < suite.n_tasks:
            raise ValueError(f"Task ID {index} is outside {name} (0–{suite.n_tasks - 1})")
        task = suite.get_task(index)
        bddl = (base / "bddl_files" / task.problem_folder / task.bddl_file).resolve(strict=True)
        initial_states = (base / "init_files" / task.problem_folder / task.init_states_file).resolve(strict=True)
        cases.append((index, task, bddl, initial_states))
    return name, cases


def evaluate_case(policy, env_type, case, *, trials, max_steps, settle, env_seed, policy_seed):
    import numpy as np
    import torch

    index, task, bddl, init_file = case
    # Upstream .pruned_init files contain NumPy objects saved with torch.save.
    states = torch.load(init_file, map_location="cpu", weights_only=False)
    count = len(states) if trials is None else trials
    if not 1 <= count <= len(states):
        raise ValueError(f"Task {index} has {len(states)} initial states, requested {count}")
    env = env_type(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256,
                   control_freq=20, hard_reset=True, controller="OSC_POSE",
                   camera_names=["agentview", "robot0_eye_in_hand"])
    results = []
    try:
        env.seed(env_seed)
        for trial in range(count):
            env.reset()
            obs = env.set_init_state(states[trial])
            for _ in range(settle):
                obs, _, _, _ = env.step([0., 0., 0., 0., 0., 0., -1.])
            policy.reset(seed=policy_seed)
            for step in range(1, max_steps + 1):
                action = np.asarray(policy.act(obs, task.language))
                if action.shape != (7,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1:
                    raise ValueError("Policy returned an invalid 7-D LIBERO action")
                obs, _, done, _ = env.step(action)
                success = bool(env.check_success())
                if success or done:
                    break
            results.append(dict(task_id=index, task=task.name, instruction=task.language,
                                trial=trial, success=success, steps=step, replans=policy.replans))
    finally:
        env.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libero-pro-root", required=True, type=Path)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--perturbation", choices=SUFFIX, default="original")
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--dataset-stats", type=Path, help="Override the archived LIBERO normalization")
    parser.add_argument("--wan-root", type=Path, help="Wan2.2 and local google/umt5-xxl for new prompts")
    parser.add_argument("--gate-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--trials", type=int, help="Number of initial states per task (default: all)")
    parser.add_argument("--max-steps", type=int, help="Override the limit for the selected suite")
    parser.add_argument("--settle", type=int, default=10)
    parser.add_argument("--env-seed", type=int, default=10000)
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument("--loops", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--nfe", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--renderer", choices=("egl", "osmesa", "glfw"), default="egl")
    parser.add_argument("--check", action="store_true", help="Validate selected benchmark asset paths")
    args = parser.parse_args()
    if (args.trials is not None and args.trials < 1 or args.max_steps is not None and args.max_steps < 1
            or args.settle < 0 or args.nfe < 1):
        parser.error("Invalid rollout bounds")
    if args.gate_checkpoint and args.loops != 4:
        parser.error("The Gate requires --loops 4")
    if not args.check and any(value is None for value in (args.checkpoint, args.cache_root, args.output_dir)):
        parser.error("--checkpoint, --cache-root and --output-dir are required for evaluation")

    root = args.libero_pro_root.resolve(strict=True)
    with TemporaryDirectory(prefix="loopwam-libero-pro-") as config:
        os.environ["LIBERO_CONFIG_PATH"] = config
        os.environ["MUJOCO_GL"] = args.renderer
        if args.renderer != "glfw":
            os.environ["PYOPENGL_PLATFORM"] = args.renderer
        suite, cases = load_suite(root, args.suite, args.perturbation, args.task_id)
        identity = dict(suite=suite, perturbation=args.perturbation, task_ids=[case[0] for case in cases])
        if args.check:
            print(json.dumps(identity, indent=2))
            return

        sys.path.insert(0, str(ROOT / "src"))
        from libero.libero.envs import OffScreenRenderEnv
        from looped_wam.backends.checkpoints import atomic_json
        from looped_wam.backends.libero_plus.loopwam.inference import create_policy

        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
        policy = create_policy(args.checkpoint, args.cache_root, device=args.device,
                               loops=args.loops, nfe=args.nfe, seed=args.policy_seed,
                               gate_checkpoint=args.gate_checkpoint, wan_root=args.wan_root,
                               text_cache=output / "text_cache" if args.wan_root else None,
                               stats_path=args.dataset_stats)
        max_steps = SUITES[args.suite] if args.max_steps is None else args.max_steps
        revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
                                  capture_output=True).stdout.strip() or None
        stats = args.dataset_stats or args.cache_root / "source_metadata/libero_normalization_stats.npy"
        protocol = dict(identity, revision=revision, checkpoint=str(args.checkpoint),
                        normalization_stats=str(stats),
                        gate_checkpoint=str(args.gate_checkpoint) if args.gate_checkpoint else None,
                        max_steps=max_steps, settle=args.settle, trials=args.trials, env_seed=args.env_seed,
                        policy_seed=args.policy_seed, nfe=args.nfe, loops=args.loops,
                        renderer=args.renderer, camera_size=256, control_hz=20,
                        replan_steps=policy.replan_steps,
                        assets=[dict(task_id=index, bddl=str(bddl), init=str(init))
                                for index, _, bddl, init in cases])
        atomic_json(output / "protocol.json", protocol)
        results = []
        for case in cases:
            results.extend(evaluate_case(policy, OffScreenRenderEnv, case, trials=args.trials,
                                         max_steps=max_steps, settle=args.settle, env_seed=args.env_seed,
                                         policy_seed=args.policy_seed))
            report = dict(trials=results, success_rate=sum(item["success"] for item in results) / len(results))
            atomic_json(output / "results.json", report)
        print(json.dumps(dict(trials=len(results), success_rate=report["success_rate"])))


if __name__ == "__main__":
    main()

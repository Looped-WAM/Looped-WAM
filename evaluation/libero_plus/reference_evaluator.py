"""LIBERO-Plus closed-loop environment runner."""
import contextlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from looped_wam.backends.checkpoints import atomic_json
from common import OFFICIAL_STEPS, REVISION


def configure_libero(root, output, renderer="egl"):
    os.environ["MUJOCO_GL"]=renderer
    os.environ.setdefault("MPLBACKEND","Agg")
    os.environ.setdefault("PYNPUT_BACKEND","dummy")
    os.environ.setdefault("NUMBA_NUM_THREADS","2")
    # Keep per-evaluation config isolated from all running jobs.
    config=Path(output)/"libero_config";config.mkdir(parents=True,exist_ok=True)
    base=root/"libero/libero"
    assets=base/"assets"
    if not (assets/"scenes/libero_tabletop_base_style.xml").is_file():
        raise FileNotFoundError(f"Missing LIBERO scene assets: {assets}; use a complete --libero-root checkout")
    fields=dict(benchmark_root=str(base),bddl_files=str(base/"bddl_files"),
        init_states=str(base/"init_files"),assets=str(assets),datasets=str(root/"datasets"))
    (config/"config.yaml").write_text(yaml.safe_dump(fields))
    os.environ["LIBERO_CONFIG_PATH"]=str(config)
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    import mujoco
    import robosuite

    version = dict(libero_revision=REVISION, mujoco=mujoco.__version__, robosuite=robosuite.__version__,
                   torch=torch.__version__, renderer=renderer, render_size=256, control_frequency=20,
                   assets=str(assets), extra_python_paths=[])
    return benchmark,OffScreenRenderEnv,version


class CaseRunner:
    def __init__(self, benchmark):
        self.benchmark = benchmark
        self.suites = {}

    def suite(self, name):
        if name not in self.suites:
            with contextlib.redirect_stdout(io.StringIO()):
                self.suites[name] = self.benchmark.get_benchmark_dict()[name]()
        return self.suites[name]


def load_init_states(suite, task_id):
    # Official LIBERO-Plus initial states include NumPy arrays. Limit PyTorch's
    # compatibility override to this upstream call.
    key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        return suite.get_task_init_states(task_id)
    finally:
        if previous is None:
            del os.environ[key]
        else:
            os.environ[key] = previous


def run_task(policy, runner, Env, versions, *, libero_root, output, job, seed, policy_seed):
    out = Path(output)
    suite_name, task_id = job["suite"], job["task_id"]
    suite = runner.suite(suite_name)
    task = suite.get_task(task_id)
    if task.name != job["name"]:
        raise ValueError(f"Unexpected case {task.name!r} for {suite_name}/{task_id}")
    task = task._replace(language=job["prompt"])
    policy.contract.text(task.language)
    protocol=dict(versions=versions,task=task._asdict(),suite=suite_name,task_id=task_id,
        checkpoint_step=policy.checkpoint_step,checkpoint=policy.checkpoint_path,
        loops=policy.loops,nfe=policy.nfe,
        replan_steps=policy.replan_steps,settling_steps=10,
        max_env_steps=OFFICIAL_STEPS[suite_name],seed=seed,policy_seed=policy_seed,
        action_horizon=32,action_dim=10,environment_action_dim=7,continuous_gripper=True,
        noise_seed_mode=policy.seed_mode,environment_lifecycle="one_per_task",hard_reset=True,
        action_backend=policy.action_backend)
    if getattr(policy, "gate_checkpoint", None):
        protocol["gate_checkpoint"] = policy.gate_checkpoint
        protocol["gate_step"] = policy.gate_step
        protocol["gate_threshold"] = policy.gate_threshold
        protocol["video_prefill_loops"] = 4
    atomic_json(out/"protocol.json",protocol)
    base=Path(libero_root)/"libero/libero"
    states = load_init_states(suite, task_id)
    env=Env(bddl_file_name=str(base/"bddl_files"/task.problem_folder/task.bddl_file),
            camera_heights=256,camera_widths=256,control_freq=20,hard_reset=True,
            controller="OSC_POSE",camera_names=["agentview","robot0_eye_in_hand"])
    env.seed(seed)
    try:
        env.reset()
        obs = env.set_init_state(states[0])
        for _ in range(protocol["settling_steps"]):
            obs, _, _, _ = env.step([0., 0., 0., 0., 0., 0., -1.])
        observation_keys = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
                            "robot0_eef_quat", "robot0_gripper_qpos")
        np.savez_compressed(out / "first_observation.npz", **{key: obs[key] for key in observation_keys})
        policy.reset(seed=policy_seed)
        start = time.perf_counter()
        replan_seconds = []
        actions = []
        for step in range(protocol["max_env_steps"]):
            before = policy.replans
            tick = time.perf_counter()
            action = policy.act(obs, task.language)
            if policy.replans != before:
                replan_seconds.append(time.perf_counter() - tick)
            if action.shape != (7,) or not np.isfinite(action).all() or np.abs(action).max() > 1:
                raise ValueError("Invalid native environment action")
            actions.append(action.copy())
            obs, _, done, _ = env.step(action)
            success = bool(env.check_success())
            if success or done:
                break
        depths = list(getattr(policy, "episode_depths", []) or [])
        trial = dict(trial=0, success=success, steps=step + 1, replans=policy.replans,
                     wall_seconds=time.perf_counter() - start, replan_seconds=replan_seconds,
                     native_actions_finite_and_bounded=True,
                     mean_action_loops=sum(depths) / len(depths) if depths else float(policy.loops),
                     action_loop_counts={str(depth): depths.count(depth) for depth in (1, 2, 3, 4)} if depths else None)
        np.save(out / "trial_000_actions.npy", np.asarray(actions))
        report = dict(protocol=protocol, trials=[trial], success_rate=float(success))
        atomic_json(out / "results.json", report)
        print(json.dumps(trial), flush=True)
    finally:
        env.close()
    return report


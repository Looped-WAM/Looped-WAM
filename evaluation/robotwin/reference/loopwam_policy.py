"""RoboTwin adapter for the published LoopWAM policy."""
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT.parents[1] / "src"))
from looped_wam.backends.robotwin.loopwam.robotwin_inference import RoboTwinLoopPolicy


def get_model(args):
    return RoboTwinLoopPolicy(
        checkpoint=args["ckpt_setting"],
        vae=args["vae_path"],
        text=args["text_path"],
        tokenizer=args["tokenizer_path"],
        dataset_stats=args["dataset_stats_path"],
        device="cuda:0",
        text_device="cpu",
        loops=int(args.get("loops", 4)),
        nfe=int(args.get("nfe", 10)),
        inference=str(args.get("inference", "baseline")),
    )


def eval(TASK_ENV, model, observation):
    obs = observation["observation"]
    images = {
        "cam_high": obs["head_camera"]["rgb"],
        "cam_left_wrist": obs["left_camera"]["rgb"],
        "cam_right_wrist": obs["right_camera"]["rgb"],
    }
    state = observation["joint_action"]["vector"]
    actions = model.predict(
        images,
        state,
        TASK_ENV.get_instruction(),
        seed=42 + model.eval_chunk_index,
    )
    model.eval_chunk_index += 1
    for action in actions:
        if TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        TASK_ENV.take_action(action, action_type="qpos")


def reset_model(model):
    model.eval_chunk_index = 0

from types import SimpleNamespace


class _RunnerAdapter:
    def __init__(self, policy):
        self.policy = policy
        self.predicted_video_episode_idx = 0
        self.runtime = SimpleNamespace(
            num_inference_steps=policy.nfe,
            num_video_inference_steps=policy.nfe,
            video_refresh_steps=tuple(range(policy.nfe)),
            model=SimpleNamespace(action_expert=SimpleNamespace(
                config=SimpleNamespace(loop_mode='published_5+5x4+5'))),
        )

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def reset(self):
        self.policy.eval_chunk_index = 0

    def reset_task_latency_stats(self):
        pass

    def reset_task_similarity_stats(self):
        pass

    def print_episode_latency_summary(self, **kwargs):
        pass

    def print_episode_similarity_summary(self):
        pass

    def print_task_similarity_summary(self):
        pass

    def close_prediction_video(self):
        pass

    def get_task_latency_summary(self):
        return {}

    def get_task_similarity_summary(self):
        return {'by_step': {}}


def get_runner_from_args(args):
    return _RunnerAdapter(get_model(args))

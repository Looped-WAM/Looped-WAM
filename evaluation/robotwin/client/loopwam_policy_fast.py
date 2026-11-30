"""Client side of the fixed-loop LoopWAM model-server evaluation.

Same public surface as the old in-process loopwam_policy.py, but
``model.predict`` becomes one TCP call to the per-GPU model server. The policy
is fixed-k: the server uses ``loops`` from the config for every denoising step.
"""
from pathlib import Path
import pickle
import socket
import struct
import sys

import numpy as np


class ServerLoopPolicy:
    def __init__(self, *, host, port, nfe=10, loops=4, timeout=600.0, **_):
        self.host = host
        self.port = int(port)
        self.nfe = int(nfe)
        self.loops = int(loops)
        self.timeout = float(timeout)
        self.episode_index = -1
        self.eval_chunk_index = 0
        self._connect()

    def _connect(self):
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.sock.settimeout(None)
        self.rfile = self.sock.makefile('rb')
        self.wfile = self.sock.makefile('wb')

    def _call(self, request):
        blob = pickle.dumps(request, protocol=4)
        self.wfile.write(struct.pack('>Q', len(blob)) + blob)
        self.wfile.flush()
        header = self.rfile.read(8)
        if not header or len(header) < 8:
            raise ConnectionError('model server closed the connection')
        (length,) = struct.unpack('>Q', header)
        response = pickle.loads(self.rfile.read(length))
        if not response.get('ok'):
            raise RuntimeError(f'model server error: {response.get("error")}')
        return response

    def ping(self):
        return self._call(dict(op='ping'))

    def reset_task(self):
        self.episode_index = -1
        self.eval_chunk_index = 0

    def reset_episode(self):
        self.episode_index += 1

    def predict(self, images, state, instruction, *, seed=0):
        payload_images = {
            name: np.asarray(frame)
            for name, frame in images.items()
        }
        request = dict(
            op='predict',
            episode=self.episode_index,
            chunk=self.eval_chunk_index,
            seed=seed,
            instruction=instruction,
            state=np.asarray(state),
            images=payload_images,
        )
        response = self._call(request)
        print(
            f"FIXED_LOOP_DRAWS episode={self.episode_index} "
            f"chunk={self.eval_chunk_index} steps={self.nfe} loops={self.loops}",
            flush=True,
        )
        return [np.asarray(action) for action in response['actions']]


def get_model(args):
    return ServerLoopPolicy(
        host=args.get('model_server_host', '127.0.0.1'),
        port=int(args['model_server_port']),
        nfe=int(args.get('nfe', 10)),
        loops=int(args.get('loops', 4)),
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
    model.reset_episode()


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

    @property
    def eval_chunk_index(self):
        return self.policy.eval_chunk_index

    @eval_chunk_index.setter
    def eval_chunk_index(self, value):
        self.policy.eval_chunk_index = value

    def reset(self):
        self.policy.reset_task()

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

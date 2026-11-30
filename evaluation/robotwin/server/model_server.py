"""Per-GPU LoopWAM predict server for the fixed-loop RoboTwin evaluation.

Same architecture as the stepwise-random server (one model process per GPU,
K simulator workers per GPU over TCP). The fixed-loop policy takes no loop
sampler: every denoising step uses ``loops`` from the config, exactly like the
in-process policy of the old pipeline.
"""
from __future__ import annotations
import argparse
import collections
import importlib.util
import os
import pickle
import random
import socketserver
import struct
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

CACHE_ROOT = Path(__file__).resolve().parents[1] / '.cache' / 'server'


def cuda_blocking_sync():
    """CU_CTX_SCHED_BLOCKING_SYNC (port of Faster-RoboTwin evalopt/cuda_sched.py).

    Must run before anything creates the CUDA context.
    """
    import ctypes
    try:
        cu = ctypes.CDLL('libcuda.so.1')
        status = {'cuInit': cu.cuInit(0)}
    except OSError:
        print('CUDA_BLOCKING_SYNC unavailable (no libcuda)', flush=True)
        return {}
    n = ctypes.c_int()
    cu.cuDeviceGetCount(ctypes.byref(n))
    setf = getattr(cu, 'cuDevicePrimaryCtxSetFlags_v2', None) or cu.cuDevicePrimaryCtxSetFlags
    for i in range(n.value):
        dev = ctypes.c_int()
        cu.cuDeviceGet(ctypes.byref(dev), i)
        setf(dev, 0x04)
    status['devices'] = n.value
    print(f'CUDA_BLOCKING_SYNC set on {n.value} device(s)', flush=True)
    return status


def load_policy_module(path):
    spec = importlib.util.spec_from_file_location('loopwam_policy_server', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['loopwam_policy_server'] = module
    spec.loader.exec_module(module)
    return module


def stateless_schedule(loop_seed, episode, nfe, choices, chunk):
    """Reproduce the in-process draws: rng seeded per episode, nfe draws per chunk."""
    rng = random.Random((loop_seed << 20) ^ episode)
    for _ in range(int(chunk) * nfe):
        rng.choice(choices)
    return [rng.choice(choices) for _ in range(nfe)]


class ServerState:
    def __init__(self, policy, loops, loop_choices, loop_seed, nfe, cache_limit=32):
        self.policy = policy
        self.fixed_loops = int(loops)
        self.loop_choices = tuple(int(v) for v in loop_choices) if loop_choices else None
        self.loop_seed = int(loop_seed)
        self.nfe = int(nfe)
        self.lock = threading.Lock()
        self.calls = 0
        # The policy caches ONE encoded instruction; with several workers the
        # instructions alternate and every predict call would re-run the ~7 s
        # CPU T5-XXL encode. Cache per instruction here; the encode is
        # deterministic, so results are unchanged.
        self.instr_cache = collections.OrderedDict()
        self.instr_cache_limit = int(cache_limit)
        self.encode_lock = threading.Lock()
        orig_encode = policy.encode_instruction

        def cached_encode(instruction):
            key = instruction.split('@')[1] if '@' in instruction else instruction
            cache = self.instr_cache
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
            # Encode on CPU under its own lock so a slow first-of-episode encode
            # does not block the GPU forwards of the other workers.
            with self.encode_lock:
                if key in cache:
                    cache.move_to_end(key)
                    return cache[key]
                encoded = orig_encode(instruction)
                cache[key] = encoded
                if len(cache) > self.instr_cache_limit:
                    cache.popitem(last=False)
            return encoded

        policy.encode_instruction = cached_encode

    def schedule(self, episode, chunk):
        if self.loop_choices is None:
            return None
        return stateless_schedule(self.loop_seed, episode, self.nfe, self.loop_choices, chunk)


def handle(state, request):
    op = request.get('op')
    if op == 'ping':
        return dict(ok=True, nfe=state.nfe, loops=state.fixed_loops, random_loops=state.loop_choices)
    if op != 'predict':
        raise ValueError(f'unknown op {op!r}')
    episode = int(request['episode'])
    chunk = int(request['chunk'])
    schedule = state.schedule(episode, chunk)
    if schedule is None:
        print(f'FIXED_LOOP_DRAWS episode={episode} '
              f'chunk={chunk} steps={state.nfe} loops={state.fixed_loops}', flush=True)
    else:
        print(f'RANDOM_LOOP_DRAWS episode={episode} '
              f'chunk={chunk} steps={state.nfe} loops={schedule}', flush=True)
    # Warm the instruction cache outside the model lock: the encode is CPU-only
    # (text_device=cpu), so it overlaps with other workers' GPU forwards.
    t0 = time.monotonic()
    try:
        state.policy.encode_instruction(request['instruction'])
    except Exception:
        pass  # predict below raises the authoritative error
    warm = time.monotonic() - t0
    with state.lock:
        t1 = time.monotonic()
        kwargs = {} if schedule is None else {'loop_sampler': schedule.__getitem__}
        actions = state.policy.predict(
            request['images'],
            request['state'],
            request['instruction'],
            seed=int(request.get('seed', 0)),
            **kwargs,
        )
        forward = time.monotonic() - t1
        state.calls += 1
    print(f"PREDICT_TIMES episode={episode} chunk={chunk} "
          f"warm={warm:.3f} forward={forward:.3f}", flush=True)
    return dict(ok=True, actions=[np.asarray(a) for a in actions], loop_schedule=schedule)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        state = self.server.state
        while True:
            header = self.rfile.read(8)
            if not header or len(header) < 8:
                return
            (length,) = struct.unpack('>Q', header)
            payload = self.rfile.read(length)
            request = pickle.loads(payload)
            try:
                response = handle(state, request)
            except Exception:
                response = dict(ok=False, error=traceback.format_exc())
                print(response['error'], flush=True)
            blob = pickle.dumps(response, protocol=4)
            self.wfile.write(struct.pack('>Q', len(blob)) + blob)


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()
    import yaml
    config = yaml.safe_load(Path(args.config).read_text())
    if int(config.get('workers_per_gpu',2)) not in (1, 2): raise ValueError('K=1 or K=2 only')

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    cache = Path(config.get('server_cache_dir', str(CACHE_ROOT / f'server_gpu{args.gpu}')))
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(cache), XDG_CACHE_HOME=str(cache),
                      HF_HOME=str(cache), TORCH_HOME=str(cache),
                      TRITON_CACHE_DIR=str(cache), CUDA_CACHE_PATH=str(cache),
                      TORCH_EXTENSIONS_DIR=str(cache),
                      PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1',
                      OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                      TOKENIZERS_PARALLELISM='false',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8')

    cuda_blocking_sync()

    import torch
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    module = load_policy_module(config['policy_module_path'])
    started = time.monotonic()
    policy = module.get_model(config)
    state = ServerState(policy,
                        loops=int(config.get('loops', 4)),
                        loop_choices=config.get('random_loops'),
                        loop_seed=int(config.get('random_loop_seed', 42)),
                        nfe=int(config.get('nfe', 10)))
    print(f'MODEL_SERVER_READY gpu={args.gpu} port={args.port} '
          f'load_seconds={time.monotonic()-started:.2f} loops={state.fixed_loops} '
          f'random_loops={state.loop_choices} '
          f'inference={getattr(policy, "inference", "baseline")}', flush=True)

    server = Server((args.host, args.port), Handler)
    server.state = state
    server.serve_forever()


if __name__ == '__main__':
    main()

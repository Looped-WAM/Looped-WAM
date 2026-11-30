"""Faster-RoboTwin-style multi-worker RoboTwin evaluator; unchanged episode protocol.

One model-server process per GPU (model_server.py) plus K simulator worker
processes per GPU (loopwam_policy_fast.py clients). Workers pull tasks from a
shared queue exactly like evaluate_worker.py; the per-episode protocol, paired
scene replay and output format are unchanged. Two migrated switches:
KEEP_RENDER_CACHE (never clear the SAPIEN render cache) and CUDA blocking sync.
Task-level retries (3 attempts, retryable ProtocolMismatch only) match the
hardened single-worker evaluator.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import socket
import struct
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'protocol'))
ALLOWED = (ROOT, *(Path(p) for p in os.environ.get("LOOPWAM_IO_ROOTS", "").split(os.pathsep) if p))

def checked(path):
    # Reject lexical escapes before any filesystem traversal.
    p = Path(os.path.abspath(path))
    roots = [r for r in ALLOWED if p == r or r in p.parents]
    if not roots:
        raise ValueError(f'Path outside allowed roots: {path}')
    root = roots[0]
    current = root
    for part in p.relative_to(root).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f'Symlink is not allowed for evaluation I/O: {current}')
    return p

def write_json(path, value):
    path = checked(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    tmp.replace(path)

@contextlib.contextmanager
def log_to(path):
    sys.stdout.flush(); sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    with checked(path).open('a', buffering=1) as out:
        try:
            os.dup2(out.fileno(), 1); os.dup2(out.fileno(), 2)
            yield
        finally:
            sys.stdout.flush(); sys.stderr.flush()
            os.dup2(saved[0], 1); os.dup2(saved[1], 2)
            for fd in saved: os.close(fd)

def setup_env(gpu, outdir, slot=None):
    tag = f'gpu{gpu}' if slot is None else f'gpu{gpu}w{slot}'
    cache = ROOT / '.cache' / 'eval' / tag
    for name in ('home','xdg','torch','hf','triton','cuda','extensions'):
        (cache/name).mkdir(parents=True, exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),
        XDG_CACHE_HOME=str(cache/'xdg'),
        TORCH_HOME=str(cache/'torch'), HF_HOME=str(cache/'hf'),
        TRITON_CACHE_DIR=str(cache/'triton'), CUDA_CACHE_PATH=str(cache/'cuda'),
        TORCH_EXTENSIONS_DIR=str(cache/'extensions'),
        PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8')

def cuda_blocking_sync():
    """CU_CTX_SCHED_BLOCKING_SYNC (Faster-RoboTwin evalopt/cuda_sched.py)."""
    import ctypes
    try:
        cu = ctypes.CDLL('libcuda.so.1')
    except OSError:
        return
    if cu.cuInit(0) != 0:
        return
    n = ctypes.c_int()
    cu.cuDeviceGetCount(ctypes.byref(n))
    setf = getattr(cu, 'cuDevicePrimaryCtxSetFlags_v2', None) or cu.cuDevicePrimaryCtxSetFlags
    for i in range(n.value):
        dev = ctypes.c_int()
        cu.cuDeviceGet(ctypes.byref(dev), i)
        setf(dev, 0x04)

def worker(gpu, slot, config, jobs, events, outdir, episodes):
    outdir = Path(outdir)
    setup_env(gpu, outdir, slot)
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    task = None
    try:
        with log_to(outdir / f'worker_gpu{gpu}_w{slot}.log'):
            cuda_blocking_sync()
            import torch
            torch.set_num_threads(4)
            import cv2
            cv2.setNumThreads(1)
            robotwin = checked(config['robotwin_root'])
            os.chdir(robotwin)
            sys.path[:0] = [str(ROOT/'client'),str(ROOT/'protocol'),str(robotwin),str(robotwin/'script'),str(robotwin/'policy'),str(robotwin/'description/utils')]
            import sapien
            import sapien.core as sapien_core
            device = sapien.Device('cuda:0')
            original_renderer = sapien_core.SapienRenderer
            original_system = sapien.render.RenderSystem
            class BoundRenderer(original_renderer):
                def __init__(self, **kwargs):
                    sapien.pysapien.render.SapienRenderer.__init__(self, device)
            class BoundRenderSystem(original_system):
                def __init__(self, *args, **kwargs):
                    if not args and 'device' not in kwargs:
                        kwargs['device'] = device
                    super().__init__(*args, **kwargs)
            sapien.SapienRenderer = sapien_core.SapienRenderer = BoundRenderer
            sapien.render.RenderSystem = BoundRenderSystem
            print(f'RENDER_DEVICE gpu={gpu} slot={slot} pci={device.pci_string}', flush=True)
            sys.path.insert(0, str(ROOT / 'sim'))
            import eval_policy as benchmark
            # KEEP_RENDER_CACHE (Faster-RoboTwin EVALOPT_KEEP_CACHE): the official loop
            # clears the SAPIEN render cache every 5 episodes; the first frame after a
            # clear costs 13-40 s of CPU and clearing never changes any rendered pixel.
            import envs._base_task as _base_task
            _orig_close_env = _base_task.Base_Task.close_env
            def _keep_cache_close_env(self, clear_cache=False):
                return _orig_close_env(self, False)
            _base_task.Base_Task.close_env = _keep_cache_close_env
            print('KEEP_RENDER_CACHE enabled', flush=True)
            from random_paired_robotwin_protocol import PairedProtocol, ProtocolMismatch
            protocol = PairedProtocol(benchmark, config, checked, write_json)
            if protocol.enabled:
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
                torch.use_deterministic_algorithms(True)
            from loopwam_policy_fast import get_runner_from_args
            from test_render import Sapien_TEST
            Sapien_TEST()
            started = time.monotonic()
            runner = get_runner_from_args(config)
            if protocol.enabled:
                runtime = runner.runtime
                print(f'RUNTIME_VALIDATED published_video_prefill_action_nfe={runtime.num_inference_steps} loop_mode={runtime.model.action_expert.config.loop_mode}', flush=True)
            print(f'WORKER_READY gpu={gpu} slot={slot} model_server={config["model_server_host"]}:{config["model_server_port"]} load_seconds={time.monotonic()-started:.2f}', flush=True)
            real_decorator = benchmark.eval_function_decorator
            def decorator(policy_name, model_name):
                if policy_name == config['policy_name'] and model_name == 'get_model':
                    return lambda args: runner
                fn = real_decorator(policy_name, model_name)
                if model_name == 'eval' and config.get('smoke_max_policy_chunks'):
                    def truncated(env, model, observation):
                        import numpy as np
                        original_action = env.take_action
                        def checked_action(action, *args, **kwargs):
                            a = np.asarray(action)
                            assert a.shape == (14,) and np.isfinite(a).all()
                            return original_action(action, *args, **kwargs)
                        env.take_action = checked_action
                        try:
                            fn(env, model, observation)
                        finally:
                            env.take_action = original_action
                        env.step_lim = env.take_action_cnt
                        print('SMOKE_CHUNK_EXECUTED actions='+str(env.take_action_cnt),flush=True)
                    return truncated
                return fn
            benchmark.eval_function_decorator = decorator
            real_eval = protocol.wrap_eval(benchmark.eval_policy)
            recorded = {}
            def measured(*args, **kwargs):
                end_seed, successes = real_eval(*args, **kwargs)
                recorded.update(successes=int(successes), end_seed=int(end_seed))
                return end_seed, successes
            benchmark.eval_policy = measured
        events.put(dict(event='ready',gpu=gpu,slot=slot))
        while True:
            task = jobs.get()
            if task is None: break
            events.put(dict(event='started',gpu=gpu,slot=slot,task=task))
            task_started = time.monotonic()
            result = None
            last_error = None
            for attempt in range(1, 4):
                try:
                    with log_to(outdir / f'{task}.log'):
                        if attempt > 1:
                            print(f'TASK_RETRY task={task} attempt={attempt} previous_error={last_error}', flush=True)
                        protocol.begin(task, episodes)
                        runner.reset()
                        runner.reset_task_latency_stats()
                        runner.reset_task_similarity_stats()
                        recorded.clear()
                        cfg = dict(config,task_name=task,episode_num=episodes,test_num=episodes)
                        print(f'EVALUATION_START task={task} gpu={gpu} slot={slot} episodes={episodes} seed={cfg["seed"]} attempt={attempt}', flush=True)
                        benchmark.main(cfg)
                        runner.print_episode_latency_summary(episode_idx=runner.predicted_video_episode_idx)
                        runner.print_episode_similarity_summary()
                        runner.print_task_similarity_summary()
                        runner.close_prediction_video()
                        latency = runner.get_task_latency_summary()
                        seeds = re.findall(r'current seed:.*?([0-9]{7,})', re.sub(r'\x1b\[[0-9;]*m','',(outdir/f'{task}.log').read_text()))
                        if protocol.enabled:
                            seeds = [r['scene_seed'] for r in protocol.records]
                        if 'successes' not in recorded or len(seeds) != episodes:
                            raise RuntimeError(f'Incomplete evaluation: {recorded}, seeds={len(seeds)}')
                        result = dict(task=task,status='completed',gpu=f'{gpu}:{slot}',episodes=episodes,
                            successes=recorded['successes'],success_rate=recorded['successes']/episodes,
                            scene_seeds=list(map(int,seeds)),wall_seconds=time.monotonic()-task_started,
                            latency=latency,similarity=runner.get_task_similarity_summary())
                        result.update(protocol.finish(result['scene_seeds']))
                        print('EVALUATION_RESULT '+json.dumps(result), flush=True)
                    break
                except ProtocolMismatch as error:
                    if not getattr(error, 'retryable', False):
                        raise
                    last_error = f'{type(error).__name__}: {error}'
                except Exception as error:
                    last_error = f'{type(error).__name__}: {error}'
                with log_to(outdir / f'{task}.log'):
                    print(f'TASK_ATTEMPT_FAILED task={task} attempt={attempt}\n{traceback.format_exc()}', flush=True)
                if attempt < 3:
                    try:
                        protocol.cleanup()
                        runner.reset()
                        torch.cuda.empty_cache()
                    except Exception:
                        with log_to(outdir / f'{task}.log'):
                            print(f'CLEANUP_FAILED task={task}\n{traceback.format_exc()}', flush=True)
                        break
                    time.sleep(5)
            if result is None:
                with log_to(outdir / f'worker_gpu{gpu}_w{slot}.log'):
                    print(f'TASK_FAILED task={task} gpu={gpu}:{slot} error={last_error}', flush=True)
                write_json(outdir/f'{task}.json',dict(task=task,status='error',gpu=f'{gpu}:{slot}',error=last_error))
                events.put(dict(event='error',gpu=gpu,slot=slot,task=task,error=last_error))
                task = None
                continue
            write_json(outdir/f'{task}.json',result)
            events.put(dict(event='completed',**result))
            task = None
        with log_to(outdir / f'worker_gpu{gpu}_w{slot}.log'):
            runner.close_prediction_video()
    except BaseException:
        error = traceback.format_exc()
        with log_to(outdir / f'worker_gpu{gpu}_w{slot}.log'):
            print(error,flush=True)
        if task:
            write_json(outdir/f'{task}.json',dict(task=task,status='error',gpu=f'{gpu}:{slot}',error=error))
        events.put(dict(event='error',gpu=gpu,slot=slot,task=task,error=error))
        raise

def ping_server(host, port, timeout=5.0):
    import pickle
    with socket.create_connection((host, port), timeout=timeout) as s:
        blob = pickle.dumps(dict(op='ping'))
        s.sendall(struct.pack('>Q', len(blob)) + blob)
        header = b''
        while len(header) < 8:
            chunk = s.recv(8 - len(header))
            if not chunk:
                raise ConnectionError('server closed during ping')
            header += chunk
        (length,) = struct.unpack('>Q', header)
        payload = b''
        while len(payload) < length:
            payload += s.recv(length - len(payload))
        return pickle.loads(payload)

def summarize(outdir, tasks, episodes):
    rows = []
    for task in tasks:
        path = outdir/f'{task}.json'
        row = json.loads(path.read_text()) if path.exists() else dict(task=task,status='pending')
        rows.append(row)
    completed = [r for r in rows if r['status']=='completed' and r['episodes']==episodes]
    complete = len(completed)==len(tasks)
    summary = dict(status='completed' if complete else 'incomplete',target_tasks=len(tasks),
        episodes_per_task=episodes,target_episodes=len(tasks)*episodes,
        completed_tasks=len(completed),completed_episodes=len(completed)*episodes,
        successes=sum(r['successes'] for r in completed),
        average_success_rate=(sum(r['success_rate'] for r in completed)/len(tasks) if complete else None),
        failed_tasks=[r['task'] for r in rows if r['status']=='error'],
        pending_tasks=[r['task'] for r in rows if r['status']=='pending'])
    write_json(outdir/'summary.json',summary)
    (outdir/'evaluation_summary.txt').write_text(
        f"Status: {summary['status']}\n"
        f"Tasks completed: {len(completed)}/{len(tasks)}\n"
        f"Episodes completed: {len(completed)*episodes}/{len(tasks)*episodes}\n"
        f"Average success rate: {100*summary['average_success_rate'] if complete else 'N/A (incomplete)'}\n"
        f"Failed tasks: {summary['failed_tasks']}\n"
    )
    global_cos={}
    with (outdir/'velocity_cosine_by_task_step.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['task','metric','step','count','avg_cos'])
        for r in completed:
            by_step=(r.get('similarity') or {}).get('by_step',{})
            for metric,steps in by_step.items():
                for step,values in steps.items():
                    count,avg=values['count'],values['avg_cos']
                    w.writerow([r['task'],metric,step,count,avg])
                    key=(metric,int(step))
                    total,weighted=global_cos.get(key,(0,0.))
                    global_cos[key]=(total+count,weighted+count*avg)
    with (outdir/'velocity_cosine_all_tasks_by_step.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['metric','step','count','avg_cos'])
        for (metric,step),(count,weighted) in sorted(global_cos.items()):
            w.writerow([metric,step,count,weighted/count])
    with (outdir/'task_success_rates.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['task','status','successes','episodes','success_rate_percent','gpu','wall_seconds'])
        for r in rows:
            w.writerow([r['task'],r['status'],r.get('successes',''),r.get('episodes',''),
                100*r['success_rate'] if 'success_rate' in r else '',r.get('gpu',''),r.get('wall_seconds','')])
    return summary

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--gpus',default='auto')
    parser.add_argument('--tasks')
    parser.add_argument('--task')
    parser.add_argument('--episode-num',type=int)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--task-config')
    parser.add_argument('--override',nargs=2,action='append',default=[])
    args=parser.parse_args()
    import yaml
    cfg_path=checked(args.config)
    config=yaml.safe_load(cfg_path.read_text())
    config['config_path']=str(cfg_path)
    if args.seed is not None: config['seed']=args.seed
    if args.task_config: config['task_config']=args.task_config
    for key,value in args.override:
        config[key]=yaml.safe_load(value)
    for key in ['robotwin_root','wan_path','ckpt_setting']:
        checked(config[key])
    config['conda_env']=''
    if int(config.get('workers_per_gpu',2)) not in (1, 2): parser.error('This 3B project supports K=1 or K=2 only')
    if config.get('random_loops') or int(config.get('loops',4)) not in (4, 6) or int(config.get('nfe',10)) != 10: parser.error('Use fixed loops=4 (published) or loops=6 (extrapolation) with nfe=10')
    episodes=args.episode_num or int(config.get('multi_episode_num',100))
    if episodes<1: parser.error('episode-num must be positive')
    tasks_path=checked(args.tasks or config['tasks_file'])
    tasks=[args.task] if args.task else [x.strip() for x in tasks_path.read_text().splitlines() if x.strip()]
    if len(tasks)!=len(set(tasks)) or not all(re.fullmatch(r'[a-zA-Z0-9_]+',t) for t in tasks):
        parser.error('Task names must be unique simple identifiers')
    if args.gpus=='auto':
        gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index','--format=csv,noheader'],text=True).split()
    else: gpus=[x.strip() for x in args.gpus.split(',') if x.strip()]
    if not gpus or not all(g.isdigit() for g in gpus) or len(set(gpus))!=len(gpus):
        parser.error('GPU IDs must be unique integers')
    gpus=[int(g) for g in gpus]
    outdir=checked(args.output_dir); outdir.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(outdir/'evaluation.lock').open('a+')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: parser.error('An evaluator already owns this output directory')
    lock.seek(0); lock.truncate(); lock.write(str(os.getpid())); lock.flush()
    manifest = dict(config=config, tasks=tasks, episodes=episodes)
    manifest_path = outdir / 'manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if any(previous.get(key) != value for key, value in manifest.items()):
            parser.error('Output directory belongs to a different evaluation')
    write_json(manifest_path, manifest)
    pending=[]
    for task in tasks:
        p=outdir/f'{task}.json'
        if not p.exists() or json.loads(p.read_text()).get('status')!='completed':
            # Never mix retry logs with a previous partial run.
            log=outdir/f'{task}.log'
            if log.exists(): log.rename(outdir/f'{task}.attempt_{time.time_ns()}.log')
            pending.append(task)
    if not pending:
        print(json.dumps(summarize(outdir,tasks,episodes))); return
    # Keep multiprocessing temporary files inside the authorized workspace.
    setup_env('launcher', outdir)
    snapshot=outdir/'deploy_policy.yml'
    snapshot.write_text(yaml.safe_dump(config,sort_keys=False))
    config['config_path']=str(snapshot)
    python=config.get('evaluation_python') or sys.executable
    k_per_gpu=int(config.get('workers_per_gpu',3))
    port_base=int(config.get('model_server_port_base',27500))
    host=str(config.get('model_server_host','127.0.0.1'))
    stagger=float(config.get('worker_stagger_seconds',3.0))
    limits_path=checked(Path(config['robotwin_root'])/'task_config/_eval_step_limit.yml')
    limits=yaml.safe_load(limits_path.read_text())
    # Long tasks first reduces the tail without splitting/reseeding any episode stream.
    pending.sort(key=lambda task: int(limits.get(task,1000)),reverse=True)
    used=gpus[:min(len(gpus),len(pending))]
    # One model server can serve every worker on the node (a chunk takes ~0.7 s,
    # far below demand), so an optional dedicated server GPU keeps the other
    # GPUs free for two simulator workers each (~7.5 GB per worker).
    single=int(config.get('single_server_gpu',-1))
    dedicated=single if single in used else -1
    server_gpus=[dedicated] if dedicated>=0 else list(used)
    def server_port(g):
        return port_base+(dedicated if dedicated>=0 else int(g))
    # ---- model servers ----
    servers={}
    for g in server_gpus:
        port=port_base+int(g)
        log=(outdir/f'server_gpu{g}.log').open('a',buffering=1)
        proc=subprocess.Popen([python,str(ROOT/'server/model_server.py'),'--config',str(snapshot),
            '--gpu',str(g),'--port',str(port),'--host',host],stdout=log,stderr=subprocess.STDOUT)
        servers[g]=(proc,log)
    try:
        for g in server_gpus:
            port=port_base+int(g)
            deadline=time.monotonic()+float(config.get('server_ready_timeout',900))
            while True:
                try:
                    pong=ping_server(host,port,timeout=5.0)
                    print(f'MODEL_SERVER_PING gpu={g} port={port} {pong}',flush=True)
                    break
                except Exception:
                    if time.monotonic()>deadline:
                        raise RuntimeError(f'model server gpu={g} not ready within timeout')
                    if servers[g][0].poll() is not None:
                        raise RuntimeError(f'model server gpu={g} exited early')
                    time.sleep(2)
        # ---- simulator workers: K per GPU, staggered start ----
        context=mp.get_context('spawn'); jobs=context.Queue(); events=context.Queue()
        for task in pending: jobs.put(task)
        server_workers=int(config.get('server_gpu_workers',1))
        worker_specs=[]
        for g in used:
            n=k_per_gpu if g!=dedicated else server_workers
            worker_specs += [(g,slot) for slot in range(n)]
        for _ in worker_specs: jobs.put(None)
        workers=[]
        for g,slot in worker_specs:
            wconfig=dict(config,model_server_port=server_port(g))
            p=context.Process(target=worker,args=(g,slot,wconfig,jobs,events,str(outdir),episodes),
                name=f'eval_gpu{g}w{slot}')
            p.start(); workers.append(p)
            time.sleep(stagger)
        print(f'START workers={len(worker_specs)} servers={len(servers)} tasks={len(pending)} episodes_per_task={episodes}',flush=True)
        try:
            while any(p.is_alive() for p in workers):
                try:
                    event=events.get(timeout=5)
                    print(json.dumps(event,ensure_ascii=False),flush=True)
                    if event['event'] in ('completed','error'): summarize(outdir,tasks,episodes)
                except queue.Empty: pass
            for p in workers: p.join()
        except KeyboardInterrupt:
            for p in workers:
                if p.is_alive(): p.terminate()
            for p in workers: p.join()
            raise
    finally:
        for g,(proc,log) in servers.items():
            if proc.poll() is None: proc.terminate()
            log.close()
        summary=summarize(outdir,tasks,episodes)
        print('SUMMARY '+json.dumps(summary),flush=True)
    if summary['status']!='completed': raise SystemExit(1)

if __name__=='__main__': main()

"""Opt-in paired episode auditing around the unmodified RoboTwin rollout loop."""
import hashlib
import json
import random
from pathlib import Path


class ProtocolMismatch(BaseException):
    """Do not let RoboTwin's expert-scene retry swallow a pairing failure."""


REPLAY_SETUP_ATTEMPTS = 40
RECORD_CONFIRM_ATTEMPTS = 3


class PairedProtocol:
    def __init__(self, benchmark, config, checked, write_json):
        self.config = config
        self.checked = checked
        self.write_json = write_json
        self.enabled = bool(config.get('paired_protocol'))
        self.records = []
        self._current_env = None
        self._setup_seed = None
        self._setup_calls = 0
        if not self.enabled:
            return
        self.options = config['paired_protocol']
        self.root = checked(self.options['directory'])
        self.root.mkdir(parents=True, exist_ok=True)
        original_factory = benchmark.class_decorator

        def factory(task):
            env = original_factory(task)
            self._current_env = env
            original_setup = env.setup_demo
            original_instruction = env.set_instruction

            def setup(*args, **kwargs):
                seed = int(kwargs.get('seed', 0))
                requested_seed = seed
                if seed != self._setup_seed:
                    self._setup_seed = seed
                    self._setup_calls = 0
                self._setup_calls += 1
                if self.reference and len(self.records) < len(self.reference):
                    seed = int(self.reference[len(self.records)]['scene_seed'])
                    kwargs['seed'] = seed
                    self._setup_seed = seed
                    if requested_seed != seed:
                        print(f'PAIRED_SEED_REPLAY task={task} episode={len(self.records)} requested={requested_seed} actual={seed}', flush=True)
                    self.current_seed = seed
                    for attempt in range(1, REPLAY_SETUP_ATTEMPTS + 1):
                        random.seed(seed)
                        try:
                            result = original_setup(*args, **kwargs)
                            break
                        except Exception as error:
                            if type(error).__name__ != 'UnStableError':
                                raise
                            if attempt == REPLAY_SETUP_ATTEMPTS:
                                mismatch = ProtocolMismatch(f'{task}: reference scene {seed} failed setup after {REPLAY_SETUP_ATTEMPTS} attempts: {error}')
                                mismatch.retryable = True
                                raise mismatch
                            env.close_env()
                elif self._setup_calls == 1:
                    # Recording, expert pre-check setup: accept only seeds that
                    # survive an immediate rebuild, so replay never lands on a
                    # borderline scene.
                    self.current_seed = seed
                    last_error = None
                    for attempt in range(1, RECORD_CONFIRM_ATTEMPTS + 1):
                        random.seed(seed)
                        try:
                            original_setup(*args, **kwargs)
                            env.close_env()
                            random.seed(seed)
                            result = original_setup(*args, **kwargs)
                            break
                        except Exception as error:
                            if type(error).__name__ != 'UnStableError':
                                raise
                            last_error = error
                            env.close_env()
                    else:
                        # Re-raise so RoboTwin's own filter skips this seed.
                        raise last_error
                else:
                    # Recording, post-expert rebuild of an already accepted seed.
                    self.current_seed = seed
                    for attempt in range(1, REPLAY_SETUP_ATTEMPTS + 1):
                        random.seed(seed)
                        try:
                            result = original_setup(*args, **kwargs)
                            break
                        except Exception as error:
                            if type(error).__name__ != 'UnStableError':
                                raise
                            if attempt == REPLAY_SETUP_ATTEMPTS:
                                mismatch = ProtocolMismatch(f'{task}: accepted scene {seed} failed rebuild after {REPLAY_SETUP_ATTEMPTS} attempts: {error}')
                                mismatch.retryable = True
                                raise mismatch
                            env.close_env()
                if self.reference and self.options.get('replay_without_expert'):
                    self.initialize_replay_metadata(task, env)
                return result

            def instruction(instruction=None):
                if self.reference and len(self.records) < len(self.reference):
                    replay_instruction = self.reference[len(self.records)]['instruction']
                    if str(instruction) != replay_instruction:
                        print(f'PAIRED_INSTRUCTION_REPLAY task={task} episode={len(self.records)} generated={instruction!r} applied={replay_instruction!r}', flush=True)
                    instruction = replay_instruction
                if self.options.get("replay_without_expert") and self.reference:
                    self.restore_reference_rng(self.reference[len(self.records)])
                import torch
                import numpy as np
                record = dict(scene_seed=self.current_seed, instruction=str(instruction),
                    torch_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                    cuda_rng_sha256=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest(),
                    numpy_rng_sha256=hashlib.sha256(repr(np.random.get_state()).encode()).hexdigest(),
                    python_rng_sha256=hashlib.sha256(repr(random.getstate()).encode()).hexdigest())
                index = len(self.records)
                if self.reference:
                    comparable = {key: value for key, value in record.items() if key != 'numpy_rng_sha256'}
                    expected_record = self.reference[index] if index < len(self.reference) else None
                    if index >= len(self.reference) or comparable != {key: value for key, value in expected_record.items() if key != 'numpy_rng_sha256'}:
                        expected = self.reference[index] if index < len(self.reference) else None
                        raise ProtocolMismatch(f'{task} episode {index}: paired scene/instruction/RNG mismatch: expected={expected}, actual={record}')
                self.setup_calls = 0
                self.records.append(record)
                print('PAIRED_EPISODE '+json.dumps(dict(task=task, episode=index, **record)), flush=True)
                return original_instruction(instruction=instruction)

            env.setup_demo = setup
            env.set_instruction = instruction
            return env
        benchmark.class_decorator = factory

    def begin(self, task, episodes):
        if not self.enabled:
            return
        self.task = task
        self.episodes = episodes
        self.records = []
        self.setup_calls = 0
        self._setup_seed = None
        self._setup_calls = 0
        self.reference_path = self.checked(self.root / f'{task}.json')
        self.reference = None
        if self.reference_path.exists():
            d = json.loads(self.reference_path.read_text())
            self.reference = self._reference_records(d, task, episodes)
        elif self.options['mode'] == 'wait_verify':
            import time as _time
            deadline = _time.monotonic() + float(self.options.get('wait_timeout_seconds', 43200))
            print(f'PAIRED_WAIT_REFERENCE task={task} reference={self.reference_path}', flush=True)
            while True:
                if self.reference_path.exists():
                    try:
                        d = json.loads(self.reference_path.read_text())
                        break
                    except (json.JSONDecodeError, OSError):
                        pass
                if _time.monotonic() >= deadline:
                    mismatch = ProtocolMismatch(f'{task}: timed out waiting for reference protocol')
                    mismatch.retryable = True
                    raise mismatch
                _time.sleep(5)
            self.reference = self._reference_records(d, task, episodes)
        elif self.options['mode'] != 'record':
            raise ProtocolMismatch(f'{task}: missing reference protocol')

    def _reference_records(self, data, task, episodes):
        records = data['episodes']
        prefix = self.options.get('allow_reference_prefix') and len(records) >= episodes
        if data['task'] != task or (len(records) != episodes and not prefix):
            raise ProtocolMismatch(f'{task}: incompatible reference episode count')
        return records[:episodes]

    def finish(self, scene_seeds):
        if not self.enabled:
            return {}
        if len(self.records) != self.episodes or [x['scene_seed'] for x in self.records] != scene_seeds:
            raise ProtocolMismatch(f'{self.task}: missing episode records or log seed mismatch')
        if self.reference is None:
            self.write_json(self.reference_path, dict(task=self.task, episodes=self.records))
        return dict(paired_episodes=self.records)

    def cleanup(self):
        if not self.enabled:
            return
        if self._current_env is not None and hasattr(self._current_env, 'close_env'):
            self._current_env.close_env()
        self._setup_seed = None
        self._setup_calls = 0

    def restore_reference_rng(self, expected):
        # setup_demo deterministically restores the scene's initial generators.
        # Recover the recorded pre-policy RNG states by advancing raw MT19937
        # words consumed by description generation. Never replace target hashes.
        import numpy as np
        import torch
        for name, state in [('torch_rng_sha256', torch.get_rng_state().numpy().tobytes()),
                            ('cuda_rng_sha256', torch.cuda.get_rng_state().cpu().numpy().tobytes())]:
            if hashlib.sha256(state).hexdigest() != expected[name] and name == 'cuda_rng_sha256':
                # CUDA uses a Philox seed/counter pair. Recover the exact recorded
                # counter, including draws previously consumed by expert planning.
                import struct
                if len(state) != 16:
                    raise ProtocolMismatch(f'{self.task}: unsupported CUDA RNG state size {len(state)}')
                for offset in range(0, 16000001, 4):
                    candidate = state[:8] + struct.pack('<Q', offset)
                    if hashlib.sha256(candidate).hexdigest() == expected[name]:
                        torch.cuda.set_rng_state(torch.tensor(list(candidate), dtype=torch.uint8))
                        state = candidate
                        print(f'PAIRED_CUDA_RNG_RESTORED offset={offset}', flush=True)
                        break
            if hashlib.sha256(state).hexdigest() != expected[name]:
                raise ProtocolMismatch(f'{self.task}: scene setup changed {name}')
        for name, get_state, advance in [
            ('python_rng_sha256', random.getstate, lambda: random.getrandbits(32))]:
            for words in range(1000001):
                if hashlib.sha256(repr(get_state()).encode()).hexdigest() == expected[name]:
                    print(f'PAIRED_RNG_RESTORED {name} words={words}', flush=True)
                    break
                advance()
            else:
                raise ProtocolMismatch(f'{self.task}: unable to reconstruct reference {name}')

    def wrap_eval(self, original):
        if not self.enabled or not self.options.get('replay_without_expert'):
            return original
        # Reuse the benchmark's action loop and scoring verbatim. Only the
        # redundant expert filter and description regeneration are replaced.
        import inspect
        source = inspect.getsource(original)
        assert source.count('    expert_check = True') == 1
        source = source.replace('    expert_check = True', '    expert_check = not bool(_paired_protocol.reference)')
        block = ('        episode_info_list = [episode_info["info"]]\n'
                 '        results = generate_episode_descriptions(args["task_name"], episode_info_list, test_num)\n'
                 '        instruction = np.random.choice(results[0][instruction_type])')
        assert source.count(block) == 1
        replacement = ('        if _paired_protocol.reference:\n'
                       '            instruction = _paired_protocol.reference[len(_paired_protocol.records)]["instruction"]\n'
                       '        else:\n' + '\n'.join('    '+line for line in block.splitlines()))
        source = source.replace(block, replacement)
        namespace = dict(original.__globals__, _paired_protocol=self)
        exec(compile(source, original.__code__.co_filename + ':paired_replay', 'exec'), namespace)
        return namespace[original.__name__]

    def initialize_replay_metadata(self, task, env):
        # These original expert preludes initialize fields used by check_success;
        # execute just those assignments, before any expert movement happens.
        required = {'put_object_cabinet': {'arm_tag', 'origin_z'},
                    'open_laptop': {'arm_tag'}, 'place_object_scale': {'arm_tag'}}
        if task not in required:
            return
        import ast, inspect, textwrap
        method = type(env).play_once
        tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
        prefix = []
        for statement in tree.body[0].body:
            if not isinstance(statement, ast.Assign):
                break
            prefix.append(statement)
        assigned = {n.attr for statement in prefix for n in ast.walk(statement)
                    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                    and n.value.id == 'self' and isinstance(n.ctx, ast.Store)}
        if not required[task].issubset(assigned):
            raise ProtocolMismatch(f'{task}: benchmark success metadata prelude changed')
        code = ast.fix_missing_locations(ast.Module(body=prefix, type_ignores=[]))
        exec(compile(code, method.__code__.co_filename, 'exec'), method.__globals__, {'self': env})

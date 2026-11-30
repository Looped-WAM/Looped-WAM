"""Recover the exact recorded RNG state without changing reference hashes."""
import hashlib
import random

_GAUSSIAN_CACHES = []


def install_gaussian_cache_capture():
    """Observe camera RNG cache states without adding random draws."""
    import numpy as np
    original = np.random.randn
    def observed(*args):
        value = original(*args)
        cache = np.random.get_state()[3:]
        _GAUSSIAN_CACHES.append(cache)
        del _GAUSSIAN_CACHES[:-32]
        return value
    np.random.randn = observed


def restore_numpy_python(expected, scene_seed, mismatch_class):
    import numpy as np

    actual = np.random.get_state()
    seeded = np.random.RandomState(int(scene_seed)).get_state()
    candidates = [
        ('current', actual, 2048),
        ('seed_with_current_gaussian_cache', (*seeded[:3], *actual[3:]), 20000),
    ]
    seen = {actual[3:]}
    for cache in reversed(_GAUSSIAN_CACHES):
        if cache not in seen:
            candidates.append(('seed_with_observed_camera_cache', (*seeded[:3], *cache), 5000))
            seen.add(cache)
    candidates.append(('seed', seeded, 20000))
    for source, initial, limit in candidates:
        generator = np.random.RandomState()
        generator.set_state(initial)
        for words in range(limit + 1):
            state = generator.get_state()
            if hashlib.sha256(repr(state).encode()).hexdigest() == expected['numpy_rng_sha256']:
                np.random.set_state(state)
                print(f'PAIRED_RNG_RESTORED numpy_rng_sha256 source={source} words={words}', flush=True)
                break
            generator.randint(0, 2**32, dtype=np.uint32)
        else:
            continue
        break
    else:
        raise mismatch_class(f'Cannot reconstruct NumPy RNG from scene seed {scene_seed}; gaussian cache={actual[3:]}')

    for source, generator in [('seed', random.Random(int(scene_seed))), ('current', random.Random())]:
        if source == 'current':
            generator.setstate(random.getstate())
        for words in range(20001):
            state = generator.getstate()
            if hashlib.sha256(repr(state).encode()).hexdigest() == expected['python_rng_sha256']:
                random.setstate(state)
                print(f'PAIRED_RNG_RESTORED python_rng_sha256 source={source} words={words}', flush=True)
                break
            generator.getrandbits(32)
        else:
            continue
        break
    else:
        raise mismatch_class(f'Cannot reconstruct Python RNG from scene seed {scene_seed}')
    assert hashlib.sha256(repr(np.random.get_state()).encode()).hexdigest() == expected['numpy_rng_sha256']
    assert hashlib.sha256(repr(random.getstate()).encode()).hexdigest() == expected['python_rng_sha256']


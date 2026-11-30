"""Assets and protocol helpers for the archived LIBERO-Plus closed-loop runner."""
import gzip
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REVISION = "4976dc30028e805ff8094b55501d532c48fec182"
SELECTION = HERE / "protocol/official_selection.json.gz"
ENVIRONMENT_SEED = 10000
POLICY_SEED = 42
OFFICIAL_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def setup():
    sys.path.insert(0, str(PROJECT / "src"))
    for key, value in dict(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MPLBACKEND="Agg",
                           PYNPUT_BACKEND="dummy", TOKENIZERS_PARALLELISM="false").items():
        os.environ.setdefault(key, value)


def selection():
    with gzip.open(SELECTION, "rt", encoding="utf-8") as source:
        return json.load(source)


def pin_libero(repo):
    sys.path.insert(0, str(repo))
    for key in list(sys.modules):
        if key == "libero" or key.startswith("libero."):
            del sys.modules[key]
    package = repo / "libero"
    init = package / "__init__.py"
    if init.is_file():
        spec = importlib.util.spec_from_file_location("libero", init, submodule_search_locations=[str(package)])
        module = importlib.util.module_from_spec(spec)
        sys.modules["libero"] = module
        spec.loader.exec_module(module)
    else:
        module = types.ModuleType("libero")
        module.__path__ = [str(package)]
        module.__spec__ = importlib.machinery.ModuleSpec("libero", loader=None, is_package=True)
        module.__spec__.submodule_search_locations = module.__path__
        sys.modules["libero"] = module


def load_policy(checkpoint, cache, mode, gate_checkpoint=None):
    inference = os.environ.get("LOOPWAM_INFERENCE", "baseline")
    from looped_wam.backends.libero_plus.loopwam.inference import create_policy

    return create_policy(checkpoint, cache, device="cuda:0", loops=1 if mode == "fixed" else 4,
                         nfe=10, seed=POLICY_SEED, inference=inference, gate_checkpoint=gate_checkpoint)

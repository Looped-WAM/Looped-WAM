# Looped-WAM environment

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/). The lockfile covers Python 3.10 on Linux x86-64 and Apple Silicon. Linux uses the CUDA 12.8 build of PyTorch 2.7.1. Apple Silicon is for CPU development checks.

```sh
# Two-stage training from encoded .pt samples, or Gate training from Oracle shards.
uv sync --locked --python 3.10
source .venv/bin/activate
python -m looped_wam_training stage1 --help
python -m looped_wam_training stage2 --help
```

To add a workflow, run the corresponding command in the same checkout. Pass all the extras you need together when syncing.

| Workflow | Command |
| --- | --- |
| Multi-GPU training with DeepSpeed and NCCL | `uv sync --locked --extra distributed` |
| Native LeRobot v2.1/v3.0 training | `uv sync --locked --extra inference --extra lerobot` |
| Wan VAE and UMT5 encoding or offline policy inference | `uv sync --locked --extra inference` |
| Collect Oracle targets from LeRobot datasets | `uv sync --locked --extra inference --extra oracle` |
| LIBERO-Plus simulation and evaluation | `uv sync --locked --extra inference --extra libero-plus` |

A compatible NVIDIA driver is required on Linux. The PyTorch wheel supplies its CUDA runtime. For a 24 GiB GPU pair, Stage 1 can place the frozen teacher on a separate card from the student and its optimizer. Select the pair with `CUDA_VISIBLE_DEVICES=0,1` and pass `--device cuda:0 --teacher-device cuda:1` to `-m looped_wam_training stage1`.

The installed package provides the training and offline prediction commands. They read `config/looped_wam.yaml` from the working directory if present. When running outside the checkout, use `--config` with your own profile or pass the required file paths explicitly. Benchmark launchers and frozen protocols are available from a repository checkout.

## Simulator dependencies

**RoboTwin.** Follow the [RoboTwin setup](https://github.com/RoboTwin-Platform/RoboTwin) at commit `bf44be51cf5717a5595ce59447f2cf5263d2aa95` for assets, SAPIEN, cuRobo, Vulkan, and simulator dependencies. Install the Looped-WAM policy dependencies into that environment using the lockfile export below. Build simulator extensions against the same PyTorch version.

```sh
uv export --locked --extra inference --no-emit-project --output-file /tmp/loopwam-inference.txt
uv pip install --python /path/to/robotwin-env/bin/python \
  --index https://download.pytorch.org/whl/cu128 -r /tmp/loopwam-inference.txt
uv pip install --python /path/to/robotwin-env/bin/python --no-deps -e .
```

Set `TMPDIR` to a short writable path if Warp/NVRTC reports that the temporary directory name is too long. Install FFmpeg for evaluation video output.

**LIBERO-Plus.** Use the [LIBERO-Plus checkout at `4976dc30028e805ff8094b55501d532c48fec182`](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) and its benchmark assets. The evaluator imports the checkout specified by `--libero-root`. Install ImageMagick with MagickWand and configure NVIDIA EGL for headless rendering. On Ubuntu 22.04 the `libmagickwand-6.q16-6` package supplies MagickWand. Set `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl` for headless runs.

**LIBERO-Pro.** Start with the `inference` and `libero-plus` extras for the policy and simulator dependencies. Use the [official LIBERO-Pro checkout and assets](https://github.com/Zxy-MLlab/LIBERO-PRO). Run evaluation with the same Python interpreter as Looped-WAM so the simulator and policy share the same PyTorch install. The Pro runner sets its own `LIBERO_CONFIG_PATH`.

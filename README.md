# Looped-WAM

**Looped-WAM: Efficient Robotic Manipulation via Looped World Action Modeling**

[Paper](https://looped-wam.github.io/assets/looped-wam.pdf) · [Project page](https://looped-wam.github.io/) · [Model repository](https://huggingface.co/flyflying/Looped-WAM) · [Documentation](docs/README.md) · [中文](README_zh.md)

Looped-WAM 3B shares parameters across recurrent blocks in its video backbone and Action Expert. It supports fixed-depth inference and adaptive action exits with a learned Gate. This repository includes two-stage training, Oracle collection and Gate training, and evaluation for RoboTwin 2.0, LIBERO-Plus, and LIBERO-Pro.

## Installation

Run commands from the repository root. The locked Linux environment uses Python 3.10 and PyTorch 2.7.1 with CUDA 12.8. See the [environment guide](docs/ENVIRONMENT.md) for NVIDIA driver requirements, simulator setup, and optional dependencies.

```sh
uv sync --locked --python 3.10 --extra inference --extra lerobot
source .venv/bin/activate
```

## Model files

The [model repository](https://huggingface.co/flyflying/Looped-WAM) currently contains the model card. The commands below require local copies of the checkpoints and assets.

| File or asset | Used for |
| --- | --- |
| Distilled video backbone | Initializes stage 2 for the matching task variant |
| RoboTwin 3B policy and matching normalization statistics | RoboTwin offline inference and closed-loop evaluation |
| LIBERO-Plus 3B policy and matching LIBERO inference assets | LIBERO offline inference, LIBERO-Plus and LIBERO-Pro evaluation |
| RoboTwin and LIBERO-Plus Gate checkpoints | Adaptive action exits for the corresponding policies |
| Wan2.2-TI2V-5B and local UMT5 tokenizer | Stage 1 teacher, online training encoders, and inference encoding as specified in the protocol |

Use local paths in [`config/looped_wam.yaml`](config/looped_wam.yaml) or override them on the command line. See the [evaluation guide](docs/EVALUATION.md) for checkpoint IDs and the [inference guide](docs/INFERENCE.md) for normalization and observation formats.

## Offline inference

Given a RoboTwin observation saved as `observation.npz`, run fixed four-loop inference on a single GPU.

```sh
python -m looped_wam.inference.predict --task robotwin \
  --checkpoint models/robotwin-policy.pt \
  --wan-root models/Wan2.2-TI2V-5B \
  --tokenizer models/Wan2.2-TI2V-5B/google/umt5-xxl \
  --input observation.npz --prompt 'Pick up the bottle' \
  --output runs/robotwin/prediction.npz
```

The RoboTwin input contains `cam_high`, `cam_left_wrist`, `cam_right_wrist`, and a 14-D `state`. The output contains an `action` array of shape `[32, 14]`.

For a LeRobot-style LIBERO observation with `main_image`, `wrist_image`, and `state10`, run the LIBERO policy with its matching inference assets.

```sh
python -m looped_wam.inference.predict --task libero \
  --checkpoint models/libero-policy.pt \
  --cache-root assets/libero_inference_assets \
  --libero-input-source dataset \
  --input libero_observation.npz \
  --prompt 'put the white mug on the left plate and put the yellow and white mug on the right plate' \
  --output runs/libero/prediction.npz
```

Use a prompt covered by the LIBERO text cache for this offline command. LIBERO returns `action_eef10` for the policy interface and `action7` for the simulator. Add `--gate-checkpoint` with the matching Gate for adaptive inference. See the [offline inference protocol](docs/INFERENCE.md#单观测-npz-格式) for native simulator observations and input formats.

## Train Looped-WAM

Select `robotwin` or `libero` with `--task`. Set `samples` in the matching profile to a local **LeRobot v2.1 or v3.0** dataset root containing `meta/info.json`, or a directory of pre-encoded `.pt` samples. Configure the teacher, encoders, and normalization paths in the same profile.

1. **Stage 1.** Distill the recurrent video backbone from frozen Wan2.2-TI2V-5B using teacher-to-student KL divergence over future latent velocity channels.
2. **Stage 2.** Load the exported video backbone, randomly initialize the Action Expert, and jointly train both branches with supervision at all four loop exits.

```sh
python -m looped_wam_training stage1 --task robotwin
python -m looped_wam_training stage2 --task robotwin \
  --video-backbone runs/robotwin/stage1/video-backbone-step00080000.pt
```

Stage 2 exports `policy-*.pt` for inference and evaluation. Keep the task variant and the pre-loop, in-loop, and post-loop layer counts consistent between the two stages. The default is 5/5/5. See the [training protocol](docs/TRAINING.md#模型训练) for multi-GPU commands, layer-count overrides, and LeRobot settings.

### Train the Gate

Collect Oracle targets with the task-specific collector, then train from the resulting shards. RoboTwin uses [`collect_robotwin.py`](src/looped_wam_gate/collect_robotwin.py) and LIBERO uses [`collect_libero.py`](src/looped_wam_gate/collect_libero.py).

```sh
python -m looped_wam_gate robotwin --oracle-root runs/robotwin-oracle --run-dir runs/robotwin-gate
python -m looped_wam_gate libero --oracle-root runs/libero-oracle --run-dir runs/libero-gate
```

Use the [Gate training protocol](docs/TRAINING.md#gate-训练) for collector commands, split handling, and checkpoint settings.

## Benchmark evaluation

| Benchmark | Runner | Protocol |
| --- | --- | --- |
| RoboTwin 2.0 | [`evaluation/robotwin/evaluate.py`](evaluation/robotwin/evaluate.py) | [Clean and randomized scenes](docs/EVALUATION.md#robotwin-20) |
| LIBERO-Plus | [`evaluation/libero_plus/evaluate.py`](evaluation/libero_plus/evaluate.py) | [Frozen case selection and aggregation](docs/EVALUATION.md#libero-plus) |
| LIBERO-Pro | [`evaluation/libero_pro/evaluate.py`](evaluation/libero_pro/evaluate.py) | [Task suites and perturbations](docs/EVALUATION.md#libero-pro) |

Install the external checkouts and their assets using the [environment guide](docs/ENVIRONMENT.md#simulator-dependencies). Each runner supports `--check` for its preflight checks. The protocols give commands for fixed-depth and adaptive evaluation, including the flags for a short rollout.

## Development

- [`src/looped_wam/`](src/looped_wam/) contains the model architecture, checkpoint loading, and inference.
- [`src/looped_wam_training/`](src/looped_wam_training/) contains Stage 1 distillation, Stage 2 joint training, and LeRobot data loading.
- [`src/looped_wam_gate/`](src/looped_wam_gate/) contains RoboTwin and LIBERO Oracle collection, Gate training, and adaptive exit logic.

Benchmark entry points and protocols live under [`evaluation/`](evaluation/).

## License and acknowledgments

See [LICENSE](LICENSE), [third-party benchmark notices](third_party/README.md), and [attribution](docs/ATTRIBUTION.md).

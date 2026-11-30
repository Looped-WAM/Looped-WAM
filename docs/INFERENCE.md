# 离线推理

按[环境配置](ENVIRONMENT.md)安装 `inference` 依赖，从仓库根目录运行。RoboTwin 和 LIBERO 各有一套模型权重、归一化统计和 Gate。安装路径可以写入[任务配置](../config/looped_wam.yaml)，也可以通过命令行覆盖。可直接运行的命令见 [README 快速开始](../README.md#offline-inference)。

## 模型资产

| 任务 | 所需文件 |
| --- | --- |
| RoboTwin | RoboTwin policy、Wan2.2 目录内的 `Wan2.2_VAE.pth` 和 `models_t5_umt5-xxl-enc-bf16.pth`，以及本地 `google/umt5-xxl` tokenizer。默认统计来自 [RoboTwin dataset stats](../src/looped_wam/resources/robotwin_dataset_stats.json) |
| LIBERO | LIBERO policy 和 `--cache-root` 指向的归档推理资产，包含文本缓存及 `source_metadata/libero_normalization_stats.npy`。离线推理使用缓存中已有的指令 |

如果使用自己的归一化统计，通过 `--dataset-stats` 指定与训练一致的文件。LIBERO-Plus 和 LIBERO-Pro 复用 LIBERO policy 及其匹配资产。

## 单观测 NPZ 格式

| 输入模式 | 图像字段 | 状态字段 |
| --- | --- | --- |
| RoboTwin | `cam_high`、`cam_left_wrist`、`cam_right_wrist` | `state`，`[14]` |
| LIBERO 仿真器，默认 | `agentview_image`、`robot0_eye_in_hand_image` | `robot0_eef_pos [3]`、`robot0_eef_quat [4]`、`robot0_gripper_qpos [2]` |
| LIBERO `--libero-input-source dataset` | `main_image`、`wrist_image` | `state10`，`[10]` |

图像均为 HWC `uint8` RGB。LIBERO 两路图像均为 `[256,256,3]`。RoboTwin 输出包含 `action [32,14]`。LIBERO 输出包含 `action_eef10 [32,10]` 和仿真器使用的 `action7 [32,7]`。

## 未来视频

两个训练阶段都在未来视频 latent 上计算监督损失。默认离线推理和闭环评测输出动作，视觉条件来自当前观测帧。LIBERO 的 Python policy 接口另支持 `predict(..., mode="joint")`，使用固定循环的 `baseline` 路径联合去噪未来视频和动作，并解码输出 RGB 视频。

## 循环设置

默认使用 `--loops 4 --nfe 10`。固定循环可用 `--loops` 选择 1 至 4 轮，或通过 `--inference fast` 启用优化路径。自适应推理传入匹配的 `--gate-checkpoint`，保持 `--loops 4 --inference baseline`。完整参数见 `python -m looped_wam.inference.predict --help`。闭环评测命令见[评测指南](EVALUATION.md)。

`--loops` 是 in-loop 的重复轮数。pre-loop、in-loop 和 post-loop 各包含多少层，由 policy checkpoint 决定。用自定义层数训练的策略需要配套的归一化资产和 Gate。

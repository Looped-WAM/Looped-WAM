# Looped-WAM

Looped-WAM 3B 官方实现。视频与动作专家均使用共享参数的循环 Transformer。

```sh
uv sync --locked --python 3.10 --extra inference --extra lerobot
source .venv/bin/activate
python -m looped_wam_training stage1 --task robotwin
python -m looped_wam_training stage2 --task robotwin
python -m looped_wam.inference.predict --task robotwin --input observation.npz \
  --prompt 'Pick up the bottle' --output prediction.npz
```

运行前，在 [`config/looped_wam.yaml`](config/looped_wam.yaml) 填写数据、Wan2.2 和 checkpoint 路径。训练的 `samples` 可直接指向本地 **LeRobot v2.1 或 v3.0** 数据集根目录，也可指定已编码的 `.pt` 样本目录。用 `--task libero` 切换到 LIBERO。第一阶段仅用 KL 散度蒸馏循环视频主干，默认 80,000 个优化步。第二阶段加载蒸馏权重，随机初始化 Action Expert，再联合训练两个分支。两阶段使用相同的 pre-loop、in-loop 和 post-loop 层数，默认 `5/5/5`。命令行参数可以覆盖配置中的值。

- [`src/looped_wam/`](src/looped_wam/) 包含模型架构、权重加载和推理。
- [`src/looped_wam_training/`](src/looped_wam_training/) 包含第一阶段蒸馏、第二阶段联合训练，以及 LeRobot 数据读取和样本编码。
- [`src/looped_wam_gate/`](src/looped_wam_gate/) 包含 RoboTwin 和 LIBERO 的 Oracle 采集、Gate 训练和自适应退出逻辑。

[`evaluation/`](evaluation/) 提供 RoboTwin、LIBERO-Plus 和 LIBERO-Pro 的评测入口。

[环境配置](docs/ENVIRONMENT.md) · [训练](docs/TRAINING.md) · [推理](docs/INFERENCE.md) · [评测](docs/EVALUATION.md) · [文档索引](docs/README.md) · [English README](README.md)

权重与资产清单和离线推理示例见 [English README](README.md)。RoboTwin、LIBERO、LIBERO-Plus 和 LIBERO-Pro 的上游来源及许可说明见 [第三方声明](third_party/README.md)。

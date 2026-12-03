# 训练

先按[环境配置](ENVIRONMENT.md)安装依赖。下面的命令从仓库根目录运行。两阶段训练和离线推理共用[任务配置](../config/looped_wam.yaml)。`--task robotwin` 和 `--task libero` 分别加载对应配置，显式命令行参数覆盖 YAML。可用 `--config` 指定另一份配置文件。

## 模型训练

第一阶段以冻结的 Wan2.2-TI2V-5B 为教师。默认将教师的物理层 `[0–4, 12–16, 25–29]` 复制到学生的 15 个物理层。学生执行 `5 + 5×4 + 5`。教师和学生接收相同的文本、加噪视频及 timestep，第一帧保持干净。对有效未来 latent 位置，在 48 个速度通道上做温度 softmax，再以 FP32 计算 `T² × KL(teacher || student)`，默认 `T=1`。第一阶段的优化目标只有这一项。

第二阶段严格读取第一阶段导出的 `video-backbone-*.pt`，随机初始化 Action Expert 和 proprio 编码器，并通过首帧因果和跨模态注意力联合更新视频与动作分支。RoboTwin 默认使用 14 维动作和状态，LIBERO 新训练默认使用原生 7 维动作和 8 维状态。两个任务都对视频和动作分别使用最后出口损失加前三个出口损失均值。两个阶段必须使用相同的 `--variant`。

两个任务的新训练共用纯循环。pre-loop 运行一次，in-loop 每轮直接接收上一轮的隐藏状态，post-loop 负责读出。含旧版跨轮残差的 LIBERO 阶段一权重需要重新蒸馏。历史 3B 评测权重仍由归档后端加载。旧版训练脚本导出的带残差阶段二 policy 需要用对应旧代码推理。新 policy 的 Gate 应使用该 policy 重新采集 Oracle 和训练。

```sh
torchrun --nproc-per-node=8 -m looped_wam_training stage1 --deepspeed --variant libero-plus \
  --teacher /models/Wan2.2-TI2V-5B --samples /data/libero-video-latents \
  --batch-size 16 --output-dir runs/libero-stage1
torchrun --nproc-per-node=8 -m looped_wam_training stage2 --deepspeed --variant libero-plus \
  --video-backbone runs/libero-stage1/video-backbone-step00080000.pt \
  --samples /data/libero-joint-latents --batch-size 16 --output-dir runs/libero-stage2
```

### 调整循环层数

在 `config/looped_wam.yaml` 的对应任务下，为 `stage1` 和 `stage2` 设置相同的 `pre_loop_layers`、`in_loop_layers`、`post_loop_layers`。也可在两个命令上同时加 `--pre-loop-layers 3 --in-loop-layers 6 --post-loop-layers 4`。这个示例每个分支有 13 个物理层，全深度执行 31 次层计算。pre-loop 与 post-loop 可以是 0，in-loop 至少为 1，三段总和最多为 30。

阶段一从教师开头取 pre-loop，从结尾取 post-loop，再从中间取连续的 in-loop 层。如果居中的一段会重叠，就在剩余区间内平移。阶段一导出的 checkpoint 会记录三段的划分，阶段二会校验；即使总层数相同，段长有差异也会报错。阶段二导出的 policy 也记录该划分，离线推理据此构建模型。现有发布协议使用默认的 `5/5/5`。改变段长后，使用新 policy 重新采集 Oracle 并训练与之匹配的 Gate。

### 直接读取 LeRobot v2.1 和 v3.0

将 `config/looped_wam.yaml` 的 `stage1.samples` 和 `stage2.samples` 指向含 `meta/info.json` 的本地 LeRobot 根目录。代码读取 `codebase_version` 自动选择 v2.1 或 v3.0，支持独立 episode 文件、共享 Parquet/MP4 分片以及 Parquet 内嵌图像。训练进程在线运行冻结的 Wan VAE，RoboTwin 另在线运行 UMT5，DataLoader worker 负责读文件和解码。通过 `wan_root` 指定 Wan2.2 目录，默认使用其中的 `google/umt5-xxl/`，可用 `tokenizer` 指定其他本地位置。显存紧张时可用 `encoder_device` 将冻结编码器放到另一块 GPU 或 CPU。

```sh
uv sync --locked --extra inference --extra lerobot
source .venv/bin/activate
python -m looped_wam_training stage1 --task robotwin --samples /data/robotwin-lerobot
python -m looped_wam_training stage2 --task robotwin --samples /data/robotwin-lerobot \
  --video-backbone runs/robotwin/stage1/video-backbone-step00080000.pt
```

- **相机和时序。** RoboTwin 将主相机与左、右腕相机拼成 384×320，LIBERO 将主视角和腕相机拼成 224×448。默认视频帧偏移 `0,4,…,32`，动作 horizon=32，LIBERO 滑窗步幅为 1，RoboTwin 为 8。可用 `cameras`、`video_stride`、`video_frames` 和 `sample_stride` 调整。`cameras` 填按上述顺序排列的逗号分隔 LeRobot 完整 feature keys。episode 末尾复制最后一帧或动作，并返回 padding mask。
- **RoboTwin。** joint 训练使用 14 维原生动作和状态，默认任务配置使用发布权重对应统计。`dataset_stats: null` 可读取数据自己的 `meta/stats.json`，或汇总 v2.1 的 `meta/episodes_stats.jsonl`。也可显式指定任一种统计文件。推理使用同一统计文件。
- **LIBERO。** 联合训练保留原生 7 维动作和 8 维状态，归一化前将补齐动作的前 6 维清零。`dataset_stats` 使用与数据对应的 Fast-WAM min/max JSON。两阶段的 `text_cache` 指向 Fast-WAM 的 `scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4` 生成的缓存。第一阶段只读取视觉和指令，两任务均无需动作统计。

### 预编码张量

训练也可读取预编码的 `.pt` 样本，每个样本一个字典，无 batch 维。两阶段均读取由 Wan2.2 冻结 VAE 和 UMT5 生成的 `encoded_latents [48,T,H,W]`、`context [L,4096]`、`context_mask [L]`，可选 `image_is_pad [1+4(T−1)]`。先按任务布局拼接相机，再用 VAE 编码 `1+4k` 帧，latent 的首帧是当前观测。第二阶段另需归一化的 `action [32,D]`、`proprio [D]`，可选 `action_is_pad [32]`。文本掩码 `True` 表示有效 token，其余掩码 `True` 表示 padding。

手头只有拼接的 RGB 和文本时，可用 `python -m looped_wam_training.encode_samples` 生成缓存。每个输入样本应提供 `video`（`uint8 [3,1+4k,H,W]`，高宽为 32 的倍数）和已格式化的 `prompt` 字符串。脚本保留动作、状态和 padding 字段。RoboTwin 使用 `--text-mask zero-padded` 以匹配公开推理；LIBERO-Plus 复现实验优先使用其归档文本缓存。

第一阶段默认 80,000 个优化步，第二阶段默认 5 个 epoch。两阶段均使用 AdamW、学习率 `1e-3`、权重衰减 `1e-3`、2,000 步 warmup、cosine 衰减和梯度裁剪 `1.0`。示例的有效全局 batch 为 128。CUDA 使用 BF16。脚本默认每 1,000 个优化步和结束时导出模型权重。第二阶段产物为 `policy-*.pt`。新训练的 7 维 LIBERO policy 需要匹配的推理适配器。归档 LIBERO 评测和 Gate 使用 EEF10 权重与统计。训练数据准备和优化器状态需要在运行环境中管理。

## Gate 训练

下面的 Oracle 采集入口读取 LeRobot v3.0 数据。已有 Oracle 分片时可直接运行对应的 Gate 训练命令。

```sh
python -m looped_wam_gate.collect_robotwin --checkpoint /models/robotwin-policy.pt \
  --dataset-root /data/robotwin --dataset-stats src/looped_wam/resources/robotwin_dataset_stats.json \
  --vae /models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
  --text /models/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth \
  --tokenizer /models/Wan2.2-TI2V-5B/google/umt5-xxl --output runs/robotwin-oracle
python -m looped_wam_gate.collect_libero --checkpoint /models/libero-policy.pt \
  --dataset-root /data/libero --cache-root /assets/libero_inference_assets --output runs/libero-oracle
python -m looped_wam_gate robotwin --oracle-root runs/robotwin-oracle --run-dir runs/robotwin-gate
python -m looped_wam_gate libero --oracle-root runs/libero-oracle --run-dir runs/libero-gate
```

Oracle 采集保存每个样本的四个 loop 出口的 loss、中间 action 特征和 episode ID。Gate 训练用原双头设计，输入宽度 1024、32 个 action tokens、最多四轮，默认训练 100,000 steps。使用各任务自己的 `src/looped_wam_gate/resources/gate_*.yaml`。如采集多 rank 分片，传 `--split` 指定覆盖全部分片的统一 episode 划分。只从可信来源加载分片与模型文件。

新采集的 Oracle 分片记录源样本索引。使用相同采集参数加 `--resume` 时，仅重新处理尚未写入分片的样本，episode 划分包含此前保存的分片。历史分片可以直接用于 Gate 训练。续采需使用带源索引和采集配置的新分片目录。

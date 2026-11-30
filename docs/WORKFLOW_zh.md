# Looped-WAM 从训练到评测

Looped-WAM 接收相机图像、任务指令和机器人状态，输出一段动作。先用 Wan2.2 蒸馏视觉分支，再给它配一个从头训练的 Action Expert。固定轮数的 policy 可以直接部署。需要自适应退出时，再用训练好的 policy 采集 Oracle 并训练 Gate。RoboTwin 和 LIBERO 使用各自的 policy、统计文件和 Gate。

## 1. 从哪里开始

| 路径 | 用途 |
| --- | --- |
| [`config/looped_wam.yaml`](../config/looped_wam.yaml) | RoboTwin 与 LIBERO 的两阶段训练、资产路径和离线推理默认值 |
| [`src/looped_wam/`](../src/looped_wam/) | 三段循环结构、视频与动作专家、权重加载和推理 |
| [`src/looped_wam_training/`](../src/looped_wam_training/) | 第一阶段蒸馏、第二阶段联合训练和 LeRobot 数据处理 |
| [`src/looped_wam_gate/`](../src/looped_wam_gate/) | RoboTwin 和 LIBERO 的 Oracle 采集、双头 Gate 训练与早退执行 |
| [`evaluation/`](../evaluation/) | 三种仿真评测入口、RoboTwin 配对记录、LIBERO-Plus 冻结清单 |
| [`third_party/`](../third_party/) | 仿真器来源、版本与许可记录 |

从仓库根目录安装。GPU 环境使用 Python 3.10 和 PyTorch 2.7.1 CUDA 12.8。以下安装同时支持 LeRobot、推理与 DeepSpeed。只跑单卡时可省略 `distributed`。LIBERO 仿真另加 `--extra libero-plus`。RoboTwin 使用上游 checkout 提供的 SAPIEN、cuRobo、任务和仿真资产，安装细节见[环境指南](ENVIRONMENT.md)。

```sh
uv sync --locked --python 3.10 --extra inference --extra lerobot --extra distributed
source .venv/bin/activate
```

准备本地 `Wan2.2-TI2V-5B`、VAE、UMT5 权重与 tokenizer。训练需要本地 LeRobot 数据或预编码张量，仿真需要对应 checkout 和资产。使用发布 policy 时还需要同任务的 checkpoint 和归一化统计，LIBERO 还需 `libero_inference_assets`。把路径填进 YAML 或用 CLI 覆盖。下面的 `/models`、`/data`、`/bench` 和 `/assets` 代表机器上的实际位置。

## 2. 两阶段训练

### 第一阶段只蒸馏视频

冻结教师 Wan2.2-TI2V-5B，复制其 0–4、12–16、25–29 层初始化默认学生。pre-loop 运行一次，中间 5 层共享参数并运行四轮，post-loop 运行一次。学生有 15 个物理层，全深度走 30 个层计算。两边以同一段文本、同一加噪视频和 timestep 为输入。首帧保持干净，loss 仅覆盖有效的未来 latent。沿 48 个预测速度通道做温度 softmax，然后计算 FP32 的 `T² × KL(teacher || student)`。默认 `T=1`。输出 `video-backbone-step00080000.pt`。

### 第二阶段联合训练视频和动作

加载第一阶段视频权重，随机初始化 Action Expert 和 proprio 编码器。视频和动作分别采 timestep、添加噪声，以 flow-matching 速度为目标，按调度器权重计算 MSE，并屏蔽 padding。首帧作为干净视觉条件，动作分支可通过注意力读视觉特征。视频和动作损失默认各乘 1，再相加。两个任务都用最后一轮损失加前三轮损失的均值。

| | RoboTwin | LIBERO |
| --- | --- | --- |
| 状态 / 动作 | 14 / 14 | EEF10 / EEF10，训练时可从仿真原生 8 维状态、7 维动作转换 |
| 相机输入 | 主视角和两路腕视角，拼成 384×320 | 主视角与腕视角，拼成 224×448 |
| 产物 | `policy-*.pt` | `policy-*.pt` |

LeRobot v2.1 / v3.0 通过 `meta/info.json` 自动识别。原生 loader 默认按 `0,4,…,32` 取 9 帧视频，取 32 步动作，每 8 帧起一个窗口。episode 末尾填充并标记 padding。VAE 和 UMT5 在线冻结编码。预编码输入则直接提供 latent、文本特征和 mask，阶段二还需动作和状态。数据路径、相机字段、统计文件以及预编码格式见[训练参考](TRAINING.md)。

```sh
TASK=robotwin  # LIBERO 改为 libero
python -m looped_wam_training stage1 --task "$TASK" \
  --samples "/data/$TASK/lerobot" --wan-root /models/Wan2.2-TI2V-5B \
  --teacher /models/Wan2.2-TI2V-5B --output-dir "runs/$TASK/stage1"
python -m looped_wam_training stage2 --task "$TASK" \
  --samples "/data/$TASK/lerobot" --wan-root /models/Wan2.2-TI2V-5B \
  --video-backbone "runs/$TASK/stage1/video-backbone-step00080000.pt" \
  --output-dir "runs/$TASK/stage2"
```

| 训练项 | 当前默认值 |
| --- | --- |
| 训练长度 | Stage 1 80,000 优化步，Stage 2 5 epoch |
| 优化器 | AdamW，LR `1e-3`，betas `0.9/0.95`，weight decay `1e-3` |
| 学习率与稳定性 | 最多 2,000 步 warmup，余下 cosine，梯度裁剪 1.0 |
| 显存与 batch | CUDA BF16，训练默认全层 activation checkpointing，每卡 batch 1，累积 1 |
| 多 GPU | 用 `torchrun --nproc-per-node=N -m looped_wam_training … --deepspeed` 启动 ZeRO-1。全局 batch = 卡数 × 每卡 batch × 累积步数 |
| 导出频率 | 每 1,000 个优化步和训练结束。产物主要保存模型参数与步数 |
| RNG | `--seed 42` 用于模型构建、DataLoader 和分布式采样器，进入训练循环前 PyTorch 改为 `42 + rank`；分布式 sampler 每 epoch 更新 |

层数通过同一个任务的 `stage1` 和 `stage2` 中的 `pre_loop_layers`、`in_loop_layers`、`post_loop_layers` 设置，也可用对应 CLI 参数。两阶段逐段一致。pre/post 可为 0，in-loop 至少 1，物理层合计至多 30。以 `3/5/4` 为例，四轮执行 `3 + 4×5 + 4 = 27` 层。推理从 checkpoint 读取层数，`--loops` 控制重复次数。

## 3. 给 policy 加一个 Gate

先为确定的 policy 采 Oracle。当前采集入口读取 LeRobot v3.0，对带噪样本测四个出口的动作损失，保存 action hidden、噪声等级和 episode ID。训练与验证按 episode 划分，默认 holdout 10%。采集的随机排列和划分由任务 seed 驱动，样本前向设置 `seed + sample_index`。

Oracle 将第 `r` 轮的误差加上算力成本 `J(r) = loss(r) + β × (r−1)/3`，用成本最小的出口生成监督。默认根据训练集的有效相邻轮改善设置 β，再按停止和继续的成本差对 BCE 加权。Gate 第一头看当前 action hidden，第二、三轮共用的头另外看与上一轮的变化；两头都看轮次和去噪进度。默认 32 tokens × 1024 通道，AdamW LR `1e-4`，batch 128，weight decay `0.01`，100,000 步，每 1,000 步验证。RoboTwin 的采集与 Gate 训练使用 `20261112`，LIBERO 使用 `20261115`。

先按[采集命令](TRAINING.md#gate-训练)产出 Oracle 分片，再运行以下命令。换 policy、训练任务或层数后重新配套采集和训练。多 rank 分片共享同一份 episode 划分。

```sh
python -m looped_wam_gate robotwin --oracle-root runs/robotwin-oracle --run-dir runs/robotwin-gate
python -m looped_wam_gate libero --oracle-root runs/libero-oracle --run-dir runs/libero-gate
```

## 4. 推理怎么跑

输入一份观测 NPZ 和指令，VAE 编码拼接后的相机图像，文本编码器或缓存提供 UMT5 特征，模型对归一化动作做去噪。返回使用训练统计反归一化后的动作。RoboTwin 输出 `[32,14]`，LIBERO 输出 `[32,10]` 并转换成可执行的 `[32,7]`。字段和形状见[推理参考](INFERENCE.md)。

```sh
python -m looped_wam.inference.predict --task robotwin \
  --checkpoint /models/robotwin-policy.pt --wan-root /models/Wan2.2-TI2V-5B \
  --tokenizer /models/Wan2.2-TI2V-5B/google/umt5-xxl \
  --input obs.npz --prompt 'Pick up the bottle.' --output action.npz \
  --loops 4 --nfe 10 --seed 42
```

- **固定**。默认每个去噪 step 使用四轮；离线 CLI 可选 1–4 轮。NFE=10 指从噪声到动作的十次求解更新。
- **固定加速**。加 `--inference fast` 走固定形状的融合算子与 CUDA Graph 路径。对比时保持 NFE、轮数、权重和输入不变。
- **自适应**。传 `--gate-checkpoint` 并保持 `--loops 4 --inference baseline`。先构建四轮视频条件的 KV 缓存，Action Expert 在每次去噪时决定深度。第 1、2、3 轮可由 Gate 提前退出，最晚第 4 轮，随后运行 post-loop。发布评测阈值 0.5，NFE 仍为 10。

## 5. RoboTwin 2.0 评测

使用 [RoboTwin 评测命令](EVALUATION.md#robotwin-20)，预期 upstream commit 为 `bf44be51cf5717a5595ce59447f2cf5263d2aa95`。发布 3B 权重为 epoch 5 / step 234830。每种场景默认 50 个任务，每任务 100 个 episode，使用 `unseen` 指令。`clean` 是标准场景，`random` 是域随机化场景。固定模式两种场景都跑四轮。自适应模式使用同一 policy 与配套 Gate，视频条件固定四轮。

| 场景和模式 | 环境与指令协议 |
| --- | --- |
| 固定 clean / random | 读取对应 `paired_clean_100/` 或 `paired_random_100/`，逐任务按记录重放场景、指令和随机状态 |
| Gate clean | 默认走专家可解性预筛选，候选 seed 从 `100000 × (1 + 42) = 4300000` 递增，之后执行 policy |
| Gate random | 使用 random 的配对场景回放，缺少或不匹配的协议记录会影响运行 |

配对协议记录的是每条 episode 的实际场景 seed、指令和 Torch CPU、CUDA、NumPy、Python RNG 摘要。例如 `adjust_bottle` 的 clean 首条归档场景使用 `4300001`。固定模式重放时校验四种 RNG 摘要。Gate random 保留 NumPy 摘要供审计，并严格校验另外三种 RNG。三条路径每个 episode 的动作噪声顺序都是 `42 + chunk_index`，`chunk_index` 从零开始。每次输出最多 32 个 14 维关节位置动作，按任务步数上限执行，再取新观测。汇总逐任务成功率、场景 seed、launch 配置及适用的配对场景记录。比较 clean 固定与 Gate 时核对实际 `scene_seeds`，默认的 clean 启动入口有两种场景来源。

```sh
python evaluation/robotwin/evaluate.py --mode fixed --scene clean \
  --robotwin-root /bench/RoboTwin --checkpoint /models/robotwin-policy.pt \
  --wan-root /models/Wan2.2-TI2V-5B --tokenizer /models/Wan2.2-TI2V-5B/google/umt5-xxl \
  --task adjust_bottle --episode-num 1 --gpus 0 --output-dir runs/robotwin-smoke
```

## 6. LIBERO-Plus 冻结评测与 LIBERO-Pro 扰动评测

### LIBERO-Plus

上游 `4976dc30028e805ff8094b55501d532c48fec182`。正式全量计划由 `official_selection.json.gz` 固定 10,030 条 case。评测按清单顺序使用 checkout 里的 BDDL 和初始化资产。每条使用 **init ID 0**、环境 seed **10000**、policy noise seed **42**。policy 每次重规划都以同一个 42 初始化动作噪声。初始状态 ID 和环境 seed 分别控制加载哪个存档状态与环境 RNG。

| Suite | 环境最大执行步数 |
| --- | --- |
| `libero_spatial` | 220 |
| `libero_object` | 280 |
| `libero_goal` | 300 |
| `libero_10` | 520 |

每个 case 256×256 渲染，20 Hz，先做 10 步 settling。计划 horizon=32，执行前 10 步后重新观测并规划。固定四轮或 Gate 最多四轮，NFE=10，Gate 阈值 0.5。两种模式共享冻结清单、初态与 policy seed。本版修正了旧版 Gate worker 被环境 seed 覆盖的行为。通过旧 worker 生成的自适应结果需要在新输出目录重跑。发布 3B policy 对应 epoch 10 / step 21370。四轮 Gate 逐 case 另记退出深度以及可选的 backbone 延迟与 FLOPs；默认 FLOPs 校准适用于 `5/5/5`。归档 quarter 复现实验使用自己的选择清单和 settling 口径。

```sh
python evaluation/libero_plus/evaluate.py --check
python evaluation/libero_plus/evaluate.py --mode fixed \
  --libero-root /bench/LIBERO-plus --checkpoint /models/libero-policy.pt \
  --cache-root /assets/libero_inference_assets --wan-root /models/Wan2.2-TI2V-5B \
  --index-start 0 --index-end 1 --gpus 0 --output-dir runs/libero-plus-first
```

全量评测去掉区间参数。Gate 运行使用 `--mode adaptive --gate-checkpoint /models/libero-plus-gate.pt`，另用独立结果目录。运行 `evaluation/libero_plus/aggregate.py` 时，`--expected` 设为实际计划条数，全量为 10030。[评测参考](EVALUATION.md#libero-plus)提供聚合命令。

### LIBERO-Pro

沿用 LIBERO policy、统计和可选 Gate。Pro 根据自己的任务注册表选场景，可跑 `original`、`object`、`spatial`、`language`、`task`、`environment` 六类。默认遍历所选任务的全部归档初态，`--trials N` 取前 N 个。每个 task 建环境后设 `--env-seed 10000`，之后顺序 reset 并加载各初态。每个 trial policy reset 到 `--policy-seed 42`，每次重规划沿用该值。默认 256×256、20 Hz、settle 10、NFE 10、重规划间隔 10，步数上限按上表。`protocol.json` 记录 simulator revision、资产、权重和参数，`results.json` 记录每个初态的结果。运行命令见[评测参考](EVALUATION.md#libero-pro)。

## 7. 怎么核对复现实验

训练的默认超参描述当前发布代码。要复现实验表格，使用对应的历史权重、评测模式和协议。保存实际运行的配置、代码和依赖版本、训练数据、归一化统计、policy/Gate 文件名、各类 RNG seed 和结果。数值轨迹还依赖数据顺序、GPU 数量、驱动和计算内核。

此前在 RTX 3090 节点验证过两套 3B 固定、加速、Gate 离线推理，两阶段 BF16 训练步，自定义 `3/5/4` 的训练、Oracle、Gate 与推理，并跑过 RoboTwin clean 和 LIBERO-Plus 各一个闭环 case。LIBERO-Pro 语言扰动的一条初态完成固定与 Gate 的 10 步短测，两次都未在短测步数上限内完成任务。完整训练和全量成功率需要各自跑完整计划。

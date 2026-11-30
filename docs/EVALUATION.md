# 仿真评测

先按[仿真器安装说明](ENVIRONMENT.md#simulator-dependencies)准备各 benchmark 的 checkout 和资产。下面的命令从仓库根目录运行。模型输入、归一化和离线调试见[推理指南](INFERENCE.md)。

## RoboTwin 2.0

```sh
python evaluation/robotwin/evaluate.py --mode fixed --scene clean \
  --robotwin-root /bench/RoboTwin --checkpoint /models/robotwin-policy.pt \
  --wan-root /models/Wan2.2-TI2V-5B --tokenizer /models/Wan2.2-TI2V-5B/google/umt5-xxl \
  --gpus 0,1 --output-dir runs/robotwin-fixed-clean
python evaluation/robotwin/evaluate.py --mode adaptive --scene random \
  --robotwin-root /bench/RoboTwin --checkpoint /models/robotwin-policy.pt \
  --wan-root /models/Wan2.2-TI2V-5B --tokenizer /models/Wan2.2-TI2V-5B/google/umt5-xxl \
  --gate-checkpoint /models/robotwin-gate.pt --gpus 0,1 --output-dir runs/robotwin-gate-random
```

- 3B RoboTwin 主权重为 epoch 5 / step 234830。NFE=10，动作 chunk 为 32×14，指令类型 `unseen`，初始 seed=42。
- 固定循环默认用原来的推理。加上 `--inference fast` 就换成全部优化都打开的最快路径。自适应 Gate 不用这个开关。LIBERO-Plus 固定循环使用同一个开关。
- `protocol/paired_clean_100/` 和 `protocol/paired_random_100/` 保存两套实际 50 任务 × 100 episodes 的回放记录。固定循环走共享模型 server、最多每卡两个仿真 worker，保持配对场景、指令和 RNG 校验。随机场景指 domain randomization；固定循环仍使用 loop=4。
- 自适应走 e5 原评测 worker，video prefill 固定四轮，action Gate 阈值 0.5。原 clean 配置使用 seed=42 的专家筛选流程，random 配置使用归档配对回放。Gate 权重是 e5 step 100000。
- `--check` 校验路径并打印解析后的配置，`--task adjust_bottle --episode-num 1` 可运行单任务单 episode。评测使用完整 RoboTwin checkout 的任务、仿真和资产。本 repo 带原闭环 evaluator 及配对协议，不要求在模拟器 checkout 中复制 policy 文件。
- 输出有逐任务日志和 JSON、成功率汇总及所用配置。

## LIBERO-Plus

```sh
python evaluation/libero_plus/evaluate.py --check
python evaluation/libero_plus/evaluate.py --mode fixed \
  --libero-root /bench/LIBERO-plus --cache-root /assets/libero_inference_assets \
  --wan-root /models/Wan2.2-TI2V-5B --checkpoint /models/libero-policy.pt \
  --gpus 0,1 --output-dir runs/libero-plus-fixed
python evaluation/libero_plus/evaluate.py --mode adaptive \
  --libero-root /bench/LIBERO-plus --cache-root /assets/libero_inference_assets \
  --wan-root /models/Wan2.2-TI2V-5B --checkpoint /models/libero-policy.pt \
  --gate-checkpoint /models/libero-plus-gate.pt --gpus 0,1 --output-dir runs/libero-plus-gate
python evaluation/libero_plus/aggregate.py --run-dirs runs/libero-plus-gate \
  --out runs/libero-plus-gate-summary --expected 10030
```

- 使用 `4976dc30028e805ff8094b55501d532c48fec182` 版本的 LIBERO-Plus，按 `protocol/official_selection.json.gz` 冻结的 **10,030** 个 case 顺序分片。评测入口直接读取清单，按传入的 checkout 加载 BDDL 与初始化资产。
- 四个 suite 的最大步数为 **220 / 280 / 300 / 520**；settle=10；第一个初始化状态；环境 seed=10000；policy noise seed=42；NFE=10；动作 horizon=32、每 10 步重新规划。固定循环默认 loop=4；自适应最大 loop=4、阈值 0.5。3B policy 为 epoch 10 / step 21370。
- `--check` 显示清单数量及评测设定。用旧版 runner 启动过的评测请使用新的输出目录。`--smoke` 运行一个 case。`--index-start` 和 `--index-end` 选择正式评测区间，保留冻结顺序。例如 `--index-start 0 --index-end 1` 可生成首个 case 的正式结果，汇总时设置 `--expected 1`。Gate 运行保存逐 denoising step 深度、时延和 FLOPs。发布的 FLOPs 校准适用于默认 `5/5/5` 结构。自定义层数时用 `--flops counter` 实测，或用 `--flops none` 关闭统计。发布的 runner 每 GPU 启动一个 worker。原双实例调度的墙钟时间口径见归档 manifest。
- `protocol/quarter/` 另存原 2,508-case quarter 选择表及 loop-2 / loop-4 计划。它采用不同的采样与 settling 口径，以上命令运行的是全量 official 协议。
- 使用完整的 LIBERO-Plus 仿真器、正确版本的 MuJoCo/robosuite，以及归档 inference assets。未缓存的文本使用 `--wan-root` 中的 T5 和 `google/umt5-xxl/` 本地 tokenizer。

## LIBERO-Pro

使用 [LIBERO-Pro 官方仓库](https://github.com/Zxy-MLlab/LIBERO-PRO) 和其发布的数据集。按官方说明将 `bddl_files` 和 `init_files` 放入 checkout 内的 `libero/libero/`。该入口用 Pro 的任务注册表选择 BDDL、初始状态与指令，使用 Looped-WAM 的 LIBERO checkpoint 执行闭环推理。RoboTwin 权重使用 14 维接口，LIBERO-Pro 使用 LIBERO 的 10 维权重和归一化资产。

```sh
python evaluation/libero_pro/evaluate.py --libero-pro-root /bench/LIBERO-PRO \
  --suite libero_spatial --perturbation language --check
python evaluation/libero_pro/evaluate.py --libero-pro-root /bench/LIBERO-PRO \
  --suite libero_spatial --perturbation language --task-id 0 --trials 1 \
  --checkpoint /models/libero-policy.pt --cache-root /assets/libero_inference_assets \
  --wan-root /models/Wan2.2-TI2V-5B --output-dir runs/libero-pro-smoke
```

- `--perturbation` 接受 `original`、`object`、`spatial`、`language`、`task` 和 `environment`，对应官方套件后缀。省略 `--task-id` 会遍历所选套件。省略 `--trials` 会使用每个任务的全部归档初始状态。
- 默认使用 256×256 的相机、20 Hz、10 个 settling step、NFE=10、四轮和每 10 步重规划。任务步数上限沿用本仓库的 LIBERO-Plus 基础套件设置，可用 `--max-steps` 覆盖。增加 `--gate-checkpoint` 可运行自适应退出。新指令需要 Wan2.2 UMT5 权重及 `--wan-root` 下的 `google/umt5-xxl/` tokenizer。
- 输出 `protocol.json` 和 `results.json`，记录上游 revision、检查点及资产路径、协议参数和逐初始状态成功率。`--check` 校验任务与资产路径。引用结果时应同时记录实际运行参数。

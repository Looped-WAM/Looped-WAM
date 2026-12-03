"""Shared optimizer loop for video distillation and joint policy training."""
import json
import math
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from looped_wam.config import ModelConfig


class TensorSamples(Dataset):
    def __init__(self, root):
        self.files = sorted(root.glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No per-sample .pt files in {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        return torch.load(self.files[index], map_location="cpu", weights_only=True)


def add_training_arguments(parser):
    parser.add_argument("--samples", type=Path, required=True, help="LeRobot dataset root or directory of encoded .pt samples")
    parser.add_argument("--wan-root", type=Path, help="Wan2.2 VAE and UMT5 weights for online LeRobot encoding")
    parser.add_argument("--tokenizer", type=Path, help="Local UMT5 tokenizer (default: WAN_ROOT/google/umt5-xxl)")
    parser.add_argument("--encoder-device", help="Device for frozen VAE and UMT5 (default: training device)")
    parser.add_argument("--dataset-stats", type=Path, help="Normalization stats for native LeRobot joint training")
    parser.add_argument("--cameras", help="Comma-separated LeRobot feature keys in task camera order")
    parser.add_argument("--sample-stride", type=int, help="Stride between LeRobot windows (LIBERO: 1, RoboTwin: 8)")
    parser.add_argument("--text-cache", type=Path, help="Fast-WAM text embedding cache for native LIBERO")
    parser.add_argument("--video-stride", type=int, default=4, help="Source frame spacing for LeRobot video targets")
    parser.add_argument("--video-frames", type=int, default=9, help="LeRobot video window length, 1 + 4k")
    parser.add_argument("--video-tolerance", type=float, help="Max video timestamp error in seconds")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("robotwin", "libero-plus"), default="robotwin")
    parser.add_argument("--pre-loop-layers", type=int, default=ModelConfig.pre_loop_layers)
    parser.add_argument("--in-loop-layers", type=int, default=ModelConfig.in_loop_layers)
    parser.add_argument("--post-loop-layers", type=int, default=ModelConfig.post_loop_layers)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--activation-checkpointing",
                        choices=("none", "all", "alternating", "two-thirds"), default="all")
    parser.add_argument("--deepspeed", action="store_true", help="Use ZeRO-1 with torchrun")
    parser.add_argument("--tiny", action="store_true", help="Use reduced widths for a smoke test")


def train(args, build, *, checkpoint_prefix, weight_decay, max_steps=None, epochs=None):
    if (min(args.batch_size, args.grad_accum) < 1 or args.workers < 0
            or min(args.warmup_steps, args.save_every) < 0 or not math.isfinite(args.lr) or args.lr <= 0):
        raise ValueError("Invalid batch size, worker count, learning rate, or step interval")
    if (max_steps is not None and max_steps < 1) or (epochs is not None and epochs < 1):
        raise ValueError("Training steps and epochs must be positive")
    online = (args.samples / "meta/info.json").is_file()
    if online:
        from .data.lerobot import LeRobotSamples

        if args.wan_root is None:
            raise ValueError("Native LeRobot training requires --wan-root for online encoding")
        joint = checkpoint_prefix == "policy"
        action_dim, proprio_dim = (14, 14) if args.variant == "robotwin" else (7, 8)
        if joint and (args.action_dim not in (None, action_dim)
                      or args.proprio_dim not in (None, proprio_dim)):
            raise ValueError(f"Native {args.variant} requires {action_dim}-D actions and {proprio_dim}-D state")
        if args.variant == "libero-plus" and (args.text_cache is None or not args.text_cache.is_dir()):
            raise ValueError("Native LIBERO training requires a Fast-WAM --text-cache directory")
        dataset = LeRobotSamples(args.samples, variant=args.variant, joint=joint, stats_path=args.dataset_stats,
                                 cameras=args.cameras, sample_stride=args.sample_stride, video_stride=args.video_stride,
                                 video_frames=args.video_frames, video_tolerance=args.video_tolerance)
    else:
        dataset = TensorSamples(args.samples)
    device = torch.device(args.device)
    rank, world = 0, 1
    if args.deepspeed:
        import deepspeed
        import torch.distributed as dist

        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
        deepspeed.init_distributed(dist_backend="nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
    elif int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Multi-process training requires --deepspeed")

    torch.manual_seed(args.seed)
    sampler = DistributedSampler(dataset, seed=args.seed, drop_last=True) if world > 1 else None
    loader = DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None,
        num_workers=args.workers, pin_memory=device.type == "cuda", drop_last=world > 1,
        generator=torch.Generator().manual_seed(args.seed))
    if not len(loader):
        raise ValueError("The sample dataset must contain at least one batch per rank")
    steps = max_steps if max_steps is not None else len(loader) * epochs // args.grad_accum
    if steps < 1:
        raise ValueError("The dataset and epoch count produce no optimizer steps")

    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    model = build(device, dtype).train()
    encoder = None
    if online:
        from .data.encoding import FrozenSampleEncoder

        encoder = FrozenSampleEncoder(args.wan_root, args.tokenizer, device=args.encoder_device or device,
                                      zero_padding_visible=True,
                                      text_cache=args.text_cache if args.variant == "libero-plus" else None)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, betas=(0.9, 0.95), weight_decay=weight_decay,
                                  fused=device.type == "cuda")
    warmup = min(args.warmup_steps, steps)

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    if args.deepspeed:
        config_path = Path(__file__).with_name("resources") / "deepspeed_zero1.json"
        config = json.loads(config_path.read_text())
        config.update(train_micro_batch_size_per_gpu=args.batch_size,
                      gradient_accumulation_steps=args.grad_accum,
                      train_batch_size=args.batch_size * world * args.grad_accum)
        engine, _, _, _ = deepspeed.initialize(
            model=model, model_parameters=parameters, optimizer=optimizer,
            lr_scheduler=scheduler, config=config)
    else:
        engine = model
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()

    torch.manual_seed(args.seed + rank)
    update, micro_step, epoch = 0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    while update < steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for batch in loader:
            if encoder is not None:
                batch = encoder(batch)
            loss, _ = engine(batch)
            finite = torch.isfinite(loss).to(torch.int32)
            if world > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError(f"Nonfinite loss before optimizer step {update + 1}")
            micro_step += 1
            boundary = micro_step % args.grad_accum == 0
            if args.deepspeed:
                engine.backward(loss)
                engine.step()
            else:
                (loss / args.grad_accum).backward()
                if boundary:
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
            if not boundary:
                continue
            update += 1
            if rank == 0 and (update == 1 or update % 10 == 0 or update == steps):
                print(f"epoch={epoch} step={update} loss={loss.detach().item():.6f}", flush=True)
            if update == steps or (args.save_every and update % args.save_every == 0):
                if rank == 0:
                    model.save_checkpoint(args.output_dir / f"{checkpoint_prefix}-step{update:08d}.pt", step=update)
                if world > 1:
                    dist.barrier()
            if update == steps:
                break
    if args.deepspeed:
        dist.destroy_process_group()

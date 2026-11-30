"""RoboTwin adapter: frozen LoopWAM epoch5-step234830 + trained double-head loop gate.

Per-forward BACKBONE-only latency (CUDA events, gate decision time subtracted) and
BACKBONE-only FLOPs (profiler-calibrated per depth with gate=None) are appended to
prof_fwd_pid<pid>.jsonl under prof_dir. VAE and text encoder run outside the timed
regions. Each action_denoise record carries `depth` = loop count used at that NFE
(denoising) step; chunk_summary carries the ordered per-NFE depth list `nfe_depths`.
Gate FLOPs/latency are reported separately (gate_flops/gate_ms) so backbone cost is
isolated; total_flops/latency_ms include the gate for reference.
"""
from pathlib import Path
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))

import looped_wam_gate.eval_policy as _gate_eval
from looped_wam_gate.eval_policy import AdaptiveRoboTwinPolicy


def get_model(args):
    policy = AdaptiveRoboTwinPolicy(
        checkpoint=args["ckpt_setting"],
        vae=args["vae_path"],
        text=args["text_path"],
        tokenizer=args["tokenizer_path"],
        dataset_stats=args["dataset_stats_path"],
        device="cuda:0",
        text_device="cpu",
        loops=int(args.get("loops", 4)),
        nfe=int(args.get("nfe", 10)),
        mode=str(args.get("gate_mode", "adaptive")),
        gate_checkpoint=args.get("gate_checkpoint"),
        threshold=float(args.get("gate_threshold", 0.5)),
        path=str(args.get("gate_path", "kvcache")),
        video_loops=int(args.get("video_loops", 4)),
    )
    policy.eval_chunk_index = 0
    if args.get("prof_dir"):
        _install_profiling(policy, args)
    return policy


def eval(TASK_ENV, model, observation):
    obs = observation["observation"]
    images = {
        "cam_high": obs["head_camera"]["rgb"],
        "cam_left_wrist": obs["left_camera"]["rgb"],
        "cam_right_wrist": obs["right_camera"]["rgb"],
    }
    state = observation["joint_action"]["vector"]
    actions = model.predict(
        images, state, TASK_ENV.get_instruction(),
        seed=42 + model.eval_chunk_index,
    )
    model.eval_chunk_index += 1
    for action in actions:
        if TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        TASK_ENV.take_action(action, action_type="qpos")


def reset_model(model):
    model.eval_chunk_index = 0
    st = getattr(model, "_prof_state", None)
    if st is not None:
        st["episode"] += 1


class _RunnerAdapter:
    def __init__(self, policy):
        self.policy = policy
        self.predicted_video_episode_idx = 0
        self.runtime = SimpleNamespace(
            num_inference_steps=policy.nfe,
            num_video_inference_steps=policy.nfe,
            video_refresh_steps=tuple(range(policy.nfe)),
            model=SimpleNamespace(action_expert=SimpleNamespace(
                config=SimpleNamespace(loop_mode='published_5+5x4+5'))),
        )

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def reset(self):
        self.policy.eval_chunk_index = 0
        st = getattr(self.policy, "_prof_state", None)
        if st is not None:
            st["episode"] += 1

    def reset_task_latency_stats(self):
        pass

    def reset_task_similarity_stats(self):
        pass

    def print_episode_latency_summary(self, **kwargs):
        pass

    def print_episode_similarity_summary(self):
        pass

    def print_task_similarity_summary(self):
        pass

    def close_prediction_video(self):
        pass

    def get_task_latency_summary(self):
        return {}

    def get_task_similarity_summary(self):
        return {'by_step': {}}


def get_runner_from_args(args):
    return _RunnerAdapter(get_model(args))


def _sum_flops(prof):
    return int(sum(getattr(e, "flops", 0) or 0 for e in prof.key_averages()))


def _calibrate_flops(policy):
    """One-time per-worker calibration: video prefill (4 loops) and action
    denoise forwards at depths 1..4, via torch.profiler FLOPs counting.
    Action calibration uses gate=None (force_d) => backbone-only FLOPs."""
    from torch.profiler import profile, ProfilerActivity

    images = {c: np.zeros((480, 640, 3), dtype=np.uint8)
              for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")}
    state0 = np.zeros(14, dtype=np.float32)
    model = policy.model
    acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with torch.inference_mode():
        first_frame, latents_action, context, mask = policy._prepare_obs(
            images, state0, "calibration", seed=0)
        model.mot.set_inference_loops(4)
        fuse = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
        t_video = torch.zeros((first_frame.shape[0],), dtype=first_frame.dtype,
                              device=first_frame.device)
        with profile(activities=acts, with_flops=True) as prof:
            (vt, _t, tmod, vctx, vctxm, vfreqs, _f, _h, _w, tpf) = model.video_expert.prepare(
                x=first_frame, timestep=t_video, context=context, context_mask=mask,
                action=None, fuse_vae_embedding_in_latents=fuse)
            vseq = int(vt.shape[1])
            am = model._build_mot_attention_mask(vseq, latents_action.shape[1], tpf, vt.device)
            geom = None
            if hasattr(model, "geometry_residual"):
                try:
                    geom = model.geometry_residual(None, None)
                except TypeError:
                    geom = None
            vt = model.add_geometry(vt, geom, vt.shape[1])
            vk, vv = model.mot.prefill_video_cache_tensor(
                video_tokens=vt, video_freqs=vfreqs, video_t_mod=tmod,
                video_context=vctx, video_context_mask=vctxm,
                video_attention_mask=am[:vseq, :vseq])
        video_flops = _sum_flops(prof)
        aam = am[vseq:, :]
        timesteps, deltas = model.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=policy.nfe, device=policy.device, dtype=latents_action.dtype)
        denoise = _gate_eval.denoise_action_kv_with_exits
        action_flops = {}
        for d in (1, 2, 3, 4):
            la = latents_action.clone()
            with profile(activities=acts, with_flops=True) as prof:
                for step_t, step_delta in zip(timesteps, deltas):
                    ta = step_t.unsqueeze(0).to(dtype=la.dtype, device=la.device)
                    pred, _stats = denoise(
                        model, la, ta, context, mask, vk, vv, aam,
                        mode=f"force_{d}", gate=None, threshold=0.5, cache_loops=4)
                    la = model.infer_action_scheduler.step(pred, step_delta, la)
            action_flops[str(d)] = _sum_flops(prof) // len(timesteps)
    gate = policy.gate
    gate_flops = {}
    for d in (1, 2, 3, 4):
        if gate is None or policy.mode not in ("adaptive", "gate"):
            gate_flops[str(d)] = 0
            continue
        T, D = gate.action_tokens, gate.hidden_dim
        n = min(d, 3)
        gate_flops[str(d)] = 2 * (T * D + 2) + max(0, n - 1) * 2 * (2 * T * D + 2)
    cal = {
        "video_prefill_flops": video_flops,
        "video_prefill_loops": 4,
        "action_flops_by_depth": action_flops,
        "gate_flops_by_depth": gate_flops,
        "nfe": policy.nfe,
        "note": "backbone-only FLOPs = video-branch conditioning KV (prepare->prefill) + Action Expert (prepare/prelude/cores/coda/post); VAE/T5 excluded; registered matmul/conv/SDPA ops only (not full theoretical FLOPs); action via force_d gate=None profiler calibration; gate flops analytic and reported separately. Timing excludes image preprocess/VAE encode/T5 encode/H2D input transfer/D2H output; latent+context pre-on-GPU, output on-GPU; scheduler.step outside timed forward; gate.decide time subtracted from action latency.",
    }
    print("PROF_CALIBRATION " + json.dumps(cal), flush=True)
    return cal


def _install_profiling(policy, args):
    prof_dir = Path(args["prof_dir"])
    prof_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "episode": -1,
        "pending": [],
        "gate_pending": [],
        "video_start": None,
        "video_t0": None,
        "nfe_step": 0,
        "boot": time.strftime("%Y%m%dT%H%M%S"),
        "flops": _calibrate_flops(policy),
        "fh": open(prof_dir / f"prof_fwd_pid{os.getpid()}.jsonl", "a", buffering=1),
    }
    (prof_dir / f"calibration_pid{os.getpid()}.json").write_text(
        json.dumps(state["flops"], indent=1))

    orig_denoise = _gate_eval.denoise_action_kv_with_exits

    def timed_denoise(*a, **k):
        state["gate_pending"] = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        t0 = time.perf_counter()
        pred, stats = orig_denoise(*a, **k)
        end.record()
        wall = (time.perf_counter() - t0) * 1e3
        state["pending"].append({
            "kind": "action_denoise",
            "depth": int(stats["used_depth"][0]),
            "nfe_step": state["nfe_step"],
            "start": start, "end": end, "wall_ms": wall,
            "gate_events": state["gate_pending"],
        })
        state["nfe_step"] += 1
        return pred, stats

    _gate_eval.denoise_action_kv_with_exits = timed_denoise

    # Isolate gate decision latency so backbone latency = denoise latency - gate time.
    if policy.gate is not None:
        orig_decide = policy.gate.decide

        def timed_decide(*a, **k):
            gs = torch.cuda.Event(enable_timing=True)
            ge = torch.cuda.Event(enable_timing=True)
            gs.record()
            out = orig_decide(*a, **k)
            ge.record()
            state["gate_pending"].append((gs, ge))
            return out

        policy.gate.decide = timed_decide

    ve = policy.model.video_expert
    orig_prepare = ve.prepare

    def timed_prepare(*a, **k):
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        state["video_start"] = ev
        state["video_t0"] = time.perf_counter()
        return orig_prepare(*a, **k)

    ve.prepare = timed_prepare

    mot = policy.model.mot
    orig_prefill = mot.prefill_video_cache_tensor

    def timed_prefill(*a, **k):
        out = orig_prefill(*a, **k)
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        state["pending"].append({
            "kind": "video_prefill",
            "depth": int(args.get("video_loops", 4)),
            "nfe_step": -1,
            "start": state["video_start"], "end": end,
            "wall_ms": (time.perf_counter() - state["video_t0"]) * 1e3,
            "gate_events": [],
        })
        return out

    mot.prefill_video_cache_tensor = timed_prefill

    orig_predict = policy.predict

    def timed_predict(images, st, instruction, *, seed=0):
        state["nfe_step"] = 0
        actions = orig_predict(images, st, instruction, seed=seed)
        _flush_chunk(policy, state)
        return actions

    policy.predict = timed_predict
    policy._prof_state = state


def _flush_chunk(policy, state):
    torch.cuda.synchronize()
    cal = state["flops"]
    chunk = policy.eval_chunk_index
    ep = state["episode"]
    tot_backbone_ms = 0.0
    tot_latency_ms = 0.0
    tot_gate_ms = 0.0
    tot_backbone_flops = 0
    tot_gate_flops = 0
    depths = []
    nfe_depths = {}
    for rec in state["pending"]:
        ms = rec["start"].elapsed_time(rec["end"])
        gate_ms = sum(gs.elapsed_time(ge) for gs, ge in rec["gate_events"])
        backbone_ms = max(0.0, ms - gate_ms)
        if rec["kind"] == "video_prefill":
            backbone_fl = cal["video_prefill_flops"]
            gate_fl = 0
        else:
            d = rec["depth"]
            backbone_fl = cal["action_flops_by_depth"][str(d)]
            gate_fl = cal["gate_flops_by_depth"][str(d)]
            depths.append(d)
            nfe_depths[rec["nfe_step"]] = d
        tot_backbone_ms += backbone_ms
        tot_latency_ms += ms
        tot_gate_ms += gate_ms
        tot_backbone_flops += backbone_fl
        tot_gate_flops += gate_fl
        state["fh"].write(json.dumps({
            "boot": state["boot"], "episode": ep, "chunk": chunk,
            "kind": rec["kind"], "nfe_step": rec["nfe_step"], "depth": rec["depth"],
            "latency_ms": round(ms, 3), "backbone_ms": round(backbone_ms, 3),
            "gate_ms": round(gate_ms, 3), "wall_ms": round(rec["wall_ms"], 3),
            "flops": int(backbone_fl), "backbone_flops": int(backbone_fl),
            "gate_flops": int(gate_fl), "total_flops": int(backbone_fl + gate_fl),
        }) + "\n")
    state["pending"] = []
    ordered_depths = [nfe_depths[i] for i in sorted(nfe_depths)]
    state["fh"].write(json.dumps({
        "boot": state["boot"], "episode": ep, "chunk": chunk, "kind": "chunk_summary",
        "model_ms": round(tot_backbone_ms, 3), "total_latency_ms": round(tot_latency_ms, 3),
        "gate_ms": round(tot_gate_ms, 3),
        "model_flops": int(tot_backbone_flops), "gate_flops": int(tot_gate_flops),
        "total_flops": int(tot_backbone_flops + tot_gate_flops),
        "n_action_fwd": len(depths),
        "mean_depth": (sum(depths) / len(depths)) if depths else None,
        "depth_hist": [depths.count(d) for d in (1, 2, 3, 4)],
        "nfe_depths": ordered_depths,
    }) + "\n")

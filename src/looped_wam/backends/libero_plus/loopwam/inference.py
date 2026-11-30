"""Inference reuses the frozen training model, modulation, masks and schedulers."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from looped_wam.initialization import stage2_inference_config, stage2_inference_mot
from .inference_contract import CacheContract,DEFAULT_RUN,resolve_checkpoint
from .libero_io import preprocess_cameras,observation_state10,eef10_to_native7
from .model import (LAYOUT,LoopWAM,LoopMoT,CacheOnlyVAE,expert_configs,
                    WanVideoDiT,ActionDiT,precompute_freqs_cis,precompute_freqs_cis_3d)


def load_frozen_vae(contract,device):
    from looped_wam.wan.models.wan22.wan_video_vae import WanVideoVAE38
    with torch.device("meta"):vae=WanVideoVAE38()
    vae.load_state_dict(load_file(str(contract.vae_path)),assign=True,strict=True)
    return vae.to(device=device,dtype=torch.bfloat16).eval().requires_grad_(False)


def load_loop_model(path,*,device="cuda:0",vae=None):
    """Load complete policy weights directly; no foundation/init weights needed."""
    payload=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
    stage2 = payload.get("training_stage") == 2
    if payload["torch_dtype"] != "torch.bfloat16" or (not stage2 and payload["loop_config"] != LAYOUT):
        raise ValueError("Different loop model or precision")
    vc,ac=expert_configs()
    if stage2:
        config = stage2_inference_config(payload, variant="libero-plus")
        vc["num_layers"] = ac["num_layers"] = config.num_layers
    with torch.device("meta"):
        video,action=WanVideoDiT(**vc),ActionDiT(**ac)
        if stage2:
            mot = stage2_inference_mot(payload, video, action, variant="libero-plus")
        else:
            mot=LoopMoT(video,action,activation_checkpointing=False)
    mot.load_state_dict(payload["mot"],assign=True,strict=True)
    video.freqs=precompute_freqs_cis_3d(vc["attn_head_dim"])
    action.freqs=precompute_freqs_cis(ac["attn_head_dim"],end=1024)
    mot.to(device=device,dtype=torch.bfloat16)
    model=LoopWAM(video,action,mot,vae if vae is not None else CacheOnlyVAE(),
        text_dim=4096,proprio_dim=10,device=device,torch_dtype=torch.bfloat16,
        video_train_shift=5.,video_infer_shift=5.,action_train_shift=1.,action_infer_shift=1.)
    model.proprio_encoder.load_state_dict(payload["proprio_encoder"],strict=True)
    from .cache import install_cached_inputs
    return install_cached_inputs(model.eval().requires_grad_(False)),int(payload["step"])


def condition_context(model,context,context_mask,normalized_proprio):
    device,dtype=model.device,model.torch_dtype
    context=torch.as_tensor(context,device=device,dtype=dtype)
    mask=torch.as_tensor(context_mask,device=device,dtype=torch.bool)
    proprio=torch.as_tensor(normalized_proprio,device=device,dtype=dtype)
    if context.ndim==2:context=context.unsqueeze(0)
    if mask.ndim==1:mask=mask.unsqueeze(0)
    if proprio.ndim==1:proprio=proprio.unsqueeze(0)
    if context.shape!=(1,128,model.text_dim) or mask.shape!=(1,128) or proprio.shape!=(1,10):
        raise ValueError("Expected base text [1,128,D] plus normalized current state [1,10]")
    return model._append_proprio_to_context(context=context,context_mask=mask,proprio=proprio)


@torch.inference_mode()
def prepare_action_condition(model,first_latents,context,context_mask,normalized_proprio,*,loops=4):
    model.eval();model.mot.set_inference_loops(loops)
    first=torch.as_tensor(first_latents,device=model.device,dtype=model.torch_dtype)
    if first.shape!=(1,48,1,14,28):raise ValueError("Inference conditions on one current latent frame only")
    context,context_mask=condition_context(model,context,context_mask,normalized_proprio)
    v,_,tm,vc,vm,freq,_,_,_,tpf=model.video_expert.prepare(
        x=first,timestep=torch.zeros(1,device=model.device,dtype=model.torch_dtype),
        context=context,context_mask=context_mask,fuse_vae_embedding_in_latents=True)
    mask=model._build_mot_attention_mask(v.shape[1],32,tpf,model.device)
    keys,values=model.mot.prefill_video_cache_tensor(v,freq,tm,vc,vm,mask[:v.shape[1],:v.shape[1]])
    return dict(first=first,context=context,context_mask=context_mask,
                keys=keys,values=values,action_mask=mask[v.shape[1]:])


def _noise(shape,seed,model):
    generator=torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(shape,generator=generator,device="cpu",dtype=torch.float32).to(
        device=model.device,dtype=model.torch_dtype)


@torch.inference_mode()
def prepare_reference_condition(model,first_latents,context,context_mask,normalized_proprio,*,loops=4):
    model.eval();model.mot.set_inference_loops(loops)
    first=torch.as_tensor(first_latents,device=model.device,dtype=model.torch_dtype)
    if first.shape!=(1,48,1,14,28):raise ValueError("Expected exactly one current latent frame")
    context,mask=condition_context(model,context,context_mask,normalized_proprio)
    video=torch.zeros((1,48,3,14,28),device=model.device,dtype=model.torch_dtype)
    video[:,:,:1]=first
    return dict(video=video,timestep_video=torch.zeros(1,device=model.device,dtype=model.torch_dtype),
        context=context,context_mask=mask,attention_mask=model._build_mot_attention_mask(294,32,98,model.device))


@torch.inference_mode()
def infer_action_latents_fast(model,first_latents,context,context_mask,normalized_proprio,
                              *,loops=4,nfe=20,seed=0):
    """Same trunk as RoboTwin ``--inference fast``: reuse, fused ops, and one CUDA graph."""
    runtime=getattr(model,"_loop_action_runtime",None)
    if runtime is None:
        raise RuntimeError("Fast inference requires configure_inference('cudagraph')")
    model.mot.set_inference_loops(loops)
    first=torch.as_tensor(first_latents,device=model.device,dtype=model.torch_dtype)
    if first.shape!=(1,48,1,14,28):
        raise ValueError("Fast inference expects one current LIBERO latent frame")
    context,mask=condition_context(model,context,context_mask,normalized_proprio)
    noise=_noise((1,32,model.action_expert.action_dim),seed,model)
    action=runtime(first,context,mask,noise,nfe)
    return dict(action=action[0].float().cpu())


@torch.inference_mode()
def infer_action_latents(model,first_latents,context,context_mask,normalized_proprio,
                         *,loops=4,nfe=20,seed=0,return_trace=False,backend="reference"):
    if backend not in ("reference","kv"):raise ValueError("Unknown action backend")
    prepare=prepare_reference_condition if backend=="reference" else prepare_action_condition
    prepared=prepare(model,first_latents,context,context_mask,normalized_proprio,loops=loops)
    x=_noise((1,32,10),seed,model)
    times,deltas=model.infer_action_scheduler.build_inference_schedule(nfe,model.device,x.dtype)
    trace=[]
    for t,delta in zip(times,deltas):
        if backend=="reference":
            _,velocity=model._joint_denoise_core(prepared["video"],x,prepared["timestep_video"],t.unsqueeze(0),
                prepared["context"],prepared["context_mask"],prepared["attention_mask"],True)
        else:
            velocity=model._denoise_action_with_video_cache(x,t.unsqueeze(0),prepared["context"],
                prepared["context_mask"],prepared["keys"],prepared["values"],prepared["action_mask"])
        x=model.infer_action_scheduler.step(velocity,delta,x)
        if return_trace:trace.append(x.detach().float().cpu().clone())
    result=dict(action=x[0].float().cpu())
    if return_trace:result["trace"]=trace
    return result


@torch.inference_mode()
def infer_joint_latents(model,first_latents,context,context_mask,normalized_proprio,
                        *,loops=4,nfe=20,seed=0,return_trace=False):
    model.eval();model.mot.set_inference_loops(loops)
    first=torch.as_tensor(first_latents,device=model.device,dtype=model.torch_dtype)
    if first.shape!=(1,48,1,14,28):raise ValueError("Expected current-frame latent [1,48,1,14,28]")
    c,cm=condition_context(model,context,context_mask,normalized_proprio)
    video=_noise((1,48,3,14,28),seed,model);video[:,:,:1]=first
    action=_noise((1,32,10),seed,model)
    mask=model._build_mot_attention_mask(294,32,98,model.device)
    tv,dv=model.infer_video_scheduler.build_inference_schedule(nfe,model.device,video.dtype)
    ta,da=model.infer_action_scheduler.build_inference_schedule(nfe,model.device,action.dtype)
    trace=[]
    for vt,vd,at,ad in zip(tv,dv,ta,da):
        pv,pa=model._joint_denoise_core(video,action,vt.unsqueeze(0),at.unsqueeze(0),c,cm,mask,True)
        video=model.infer_video_scheduler.step(pv,vd,video)
        action=model.infer_action_scheduler.step(pa,ad,action)
        video[:,:,:1]=first
        if return_trace:trace.append(action.detach().float().cpu().clone())
    result=dict(action=action[0].float().cpu(),video_latents=video)
    if return_trace:result["trace"]=trace
    return result


class LiberoLoopPolicy:
    def __init__(self,model,contract,*,loops=4,nfe=20,replan_steps=10,seed=0,checkpoint_step=None,checkpoint_path=None,seed_mode="fixed",action_backend="reference",inference="baseline"):
        if loops not in (1,2,3,4) or nfe<1 or not 1<=replan_steps<=32:raise ValueError("Invalid inference bounds")
        if inference not in ("baseline","fast"):raise ValueError("inference must be baseline or fast")
        self.model,self.contract=model,contract
        self.loops,self.nfe,self.replan_steps=loops,nfe,replan_steps
        self.inference=inference
        if seed_mode not in ("fixed","per_replan"):raise ValueError("Unknown noise seed mode")
        self.seed_mode=seed_mode
        if action_backend not in ("reference","kv"):raise ValueError("Unknown action backend")
        self.action_backend=action_backend
        if inference=="fast":
            model.configure_inference("cudagraph",max_graphs=5,fused_ops=True)
        self.checkpoint_step=checkpoint_step
        self.checkpoint_path=None if checkpoint_path is None else str(Path(checkpoint_path).resolve())
        self.reset(seed=seed)

    @classmethod
    def from_checkpoint(cls,*,run_dir=DEFAULT_RUN,checkpoint=None,cache_root=None,device="cuda:0",**kwargs):
        contract=CacheContract() if cache_root is None else CacheContract(cache_root)
        path=resolve_checkpoint(run_dir,checkpoint)
        vae=load_frozen_vae(contract,device)
        model,step=load_loop_model(path,device=device,vae=vae)
        return cls(model,contract,checkpoint_step=step,checkpoint_path=path,**kwargs)

    def reset(self,*,seed=0):
        self.seed=int(seed);self.replans=0;self.pending=deque();self.prompt=None

    @torch.inference_mode()
    def predict(self,main,wrist,state10,prompt,*,source="libero",mode="action",seed=None):
        if mode not in ("action","joint"):raise ValueError("mode must be action or joint")
        context,mask=self.contract.text(prompt)
        normalized=self.contract.normalizer.normalize(state10,state=True)
        pixels=preprocess_cameras(main,wrist,source=source)
        first=self.model.vae.model.encode(pixels.to(self.model.device).unsqueeze(2),self.model.vae.scale)
        if mode=="joint" and self.inference=="fast":
            raise ValueError("Fast inference is the action trunk")
        function=infer_action_latents_fast if mode=="action" and self.inference=="fast" else (
            infer_action_latents if mode=="action" else infer_joint_latents)
        kwargs=dict(loops=self.loops,nfe=self.nfe,seed=self.seed if seed is None else seed)
        if mode=="action" and self.inference!="fast":kwargs["backend"]=self.action_backend
        result=function(self.model,first,context,mask,normalized,**kwargs)
        raw=self.contract.normalizer.denormalize(result["action"].numpy())
        output=dict(action_normalized=result["action"].numpy(),action_eef10=raw,
                    action7=eef10_to_native7(raw),checkpoint_step=self.checkpoint_step)
        if mode=="joint":
            video=self.model.vae.model.decode(result["video_latents"],self.model.vae.scale)
            output["video"]=((video[0].float().clamp(-1,1)+1)*127.5).to(torch.uint8).permute(1,2,3,0).cpu().numpy()
        return output

    def act(self,obs,prompt):
        if prompt!=self.prompt:self.pending.clear();self.prompt=prompt
        if not self.pending:
            result=self.predict(obs["agentview_image"],obs["robot0_eye_in_hand_image"],
                observation_state10(obs),prompt,seed=self.seed+(self.replans if self.seed_mode=="per_replan" else 0))
            self.pending.extend(result["action7"][:self.replan_steps].copy())
            self.replans+=1
        return self.pending.popleft().copy()


def create_policy(checkpoint, cache_root, *, device, loops=4, nfe=10, seed=42,
                  inference="baseline", gate_checkpoint=None, text_cache=None, wan_root=None, stats_path=None):
    """Load the LIBERO policy and optional adaptive Gate for any LIBERO suite."""
    if gate_checkpoint is not None and (loops != 4 or inference != "baseline"):
        raise ValueError("Adaptive LIBERO inference requires four video loops and baseline mode")
    if (wan_root is None) != (text_cache is None):
        raise ValueError("Supply both wan_root and text_cache for uncached prompts")
    contract = CacheContract(cache_root)
    if stats_path is not None:
        from .libero_io import EEFNormalizer, read_eef_stats

        contract.normalizer = EEFNormalizer(read_eef_stats(stats_path))
    if wan_root is not None:
        from .text import PlusText

        contract.text = PlusText(contract, Path(text_cache), Path(wan_root), device=device)
    model, step = load_loop_model(checkpoint, device=device, vae=load_frozen_vae(contract, device))
    options = dict(nfe=nfe, seed=seed, checkpoint_step=step, checkpoint_path=checkpoint)
    if gate_checkpoint is not None:
        from looped_wam_gate.libero_gate_policy import GatedLiberoPolicy, load_gate

        gate, gate_step = load_gate(gate_checkpoint, model.device)
        return GatedLiberoPolicy(model, contract, gate, gate_checkpoint=gate_checkpoint,
                                 gate_step=gate_step, threshold=0.5, **options)
    return LiberoLoopPolicy(model, contract, loops=loops, inference=inference, **options)

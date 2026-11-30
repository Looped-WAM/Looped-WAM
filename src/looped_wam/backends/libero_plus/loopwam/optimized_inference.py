"""Inference-only Looped-WAM trunk: per-request conditioning reuse and CUDA graphs.

No quantization, denoising-step reduction, or cross-observation KV reuse.
Each graph owns its buffers; calls on one runtime must be serialized.
"""
from collections import OrderedDict
import time
import torch
from looped_wam.transformer.wan_video_dit import flash_attention, modulate
from looped_wam.recurrence import DEFAULT_LOOP_LAYERS

class LoopActionRuntime:
    def __init__(self, model, mode="cudagraph", max_graphs=5, fused_ops=True):
        if mode not in ("eager", "cudagraph"):
            raise ValueError("mode must be eager or cudagraph")
        if max_graphs < 1:
            raise ValueError("max_graphs must be positive")
        self.model = model
        self.fused_ops = fused_ops
        self.video_constants = OrderedDict()
        self.action_constants = OrderedDict()
        from looped_wam.transformer.wan_video_dit import rope_apply
        self.rms = lambda module,x: module(x)
        self.modulate, self.gate, self.rope = modulate, lambda x,g,r:x+g*r, rope_apply
        if fused_ops:
            from .inference_kernels import modulate as fm, gate as fg, rms
            self.rms = rms
            self.modulate, self.gate = fm, fg
        self.mode = mode
        self.max_graphs = max_graphs
        self.graphs = OrderedDict()
        self.capture_seconds = {}
        self.hits = self.misses = 0

    def clear(self):
        self.graphs.clear()
        self.video_constants.clear()
        self.action_constants.clear()
        self.capture_seconds.clear()

    def _context_kv(self, expert, context):
        # Physical blocks share conditioning across repeated core rounds/steps.
        return [(self.rms(b.cross_attn.norm_k,b.cross_attn.k(context)),
                 b.cross_attn.v(context)) for b in expert.blocks]

    def _post(self, block, residual, mixed, gate, shift, scale, mlp_gate, kv, mask):
        x = self.gate(residual, gate, block.self_attn.o(mixed))
        cross = block.cross_attn
        q = self.rms(cross.norm_q,cross.q(block.norm3(x)))
        x = x + cross.o(flash_attention(q, kv[0], kv[1], block.num_heads,
                                       ctx_mask=mask))
        return self.gate(x, mlp_gate, block.ffn(self.modulate(block.norm2(x), shift, scale)))


    def _io(self, expert, block, x, freqs, tmod):
        if not self.fused_ops:
            return self.model.mot._build_expert_attention_io(expert,block,x,freqs,tmod)
        shift,scale,gate,mlp_shift,mlp_scale,mlp_gate = self.model.mot._split_modulation(block,tmod)
        z = self.modulate(block.norm1(x),shift,scale)
        attn = block.self_attn
        q,k,v = attn.q(z),attn.k(z),attn.v(z)
        q = self.rope(self.rms(attn.norm_q,q),freqs,block.num_heads)
        k = self.rope(self.rms(attn.norm_k,k),freqs,block.num_heads)
        return q,k,v,x,gate,mlp_shift,mlp_scale,mlp_gate,False

    def _forward(self, latent, context, mask, noise, steps, sigma_shift, geometry):
        m = self.model
        vexp, aexp, mot = m.video_expert, m.action_expert, m.mot
        plan = mot.plan()
        pre = getattr(mot, "loop_layers", DEFAULT_LOOP_LAYERS)[0]
        legacy = getattr(mot, "injections", None)
        vk = (tuple(latent.shape), latent.device, latent.dtype)
        constants = self.video_constants.get(vk)
        if constants is None:
            prepared = vexp.prepare(
                x=latent, timestep=torch.zeros(latent.shape[0],device=latent.device,dtype=latent.dtype),
                context=context, context_mask=mask, action=None, fuse_vae_embedding_in_latents=True)
            v, _, vmod, vc, vmask, vf = prepared[:6]
            tpf = prepared[-1]
            # A single observed frame has timestep zero at every token. Preserve
            # the original GEMM result, then broadcast its identical rows.
            if torch.equal(vmod, vmod[:, :1].expand_as(vmod)):
                vmod = vmod[:, :1].clone()
            self.video_constants[vk] = (vmod, vf, tpf)
            if len(self.video_constants) > self.max_graphs:
                self.video_constants.popitem(last=False)
        else:
            self.video_constants.move_to_end(vk)
            vmod, vf, tpf = constants
            v = vexp.patchify(latent).flatten(2).transpose(1,2).contiguous()
            vc = vexp.text_embedding(context)
            vmask = mask.unsqueeze(1).expand(-1,v.shape[1],-1)
        v = m.add_geometry(v, geometry, tpf)
        nvideo, naction = v.shape[1], noise.shape[1]
        attn_mask = m._build_mot_attention_mask(nvideo, naction, tpf, v.device)
        vself = attn_mask[:nvideo, :nvideo]
        aself = attn_mask[nvideo:]
        vcmask = vmask.unsqueeze(1)
        vckv = self._context_kv(vexp, vc)
        video_k, video_v = [], []
        injection = legacy["video"](v) if legacy is not None and pre == 0 else None
        for pos, i in enumerate(plan):
            if injection is not None and i == pre and pos > pre:
                v = v + injection
            block = vexp.blocks[i]
            if pos == len(plan)-1:
                # The action branch only consumes K/V from this input. Its video
                # output never feeds any subsequent layer.
                shift, scale, *_ = mot._split_modulation(block, vmod)
                z = self.modulate(block.norm1(v), shift, scale)
                from looped_wam.transformer.wan_video_dit import rope_apply
                k = self.rope(self.rms(block.self_attn.norm_k,block.self_attn.k(z)), vf, block.num_heads)
                value = block.self_attn.v(z)
            else:
                q,k,value,residual,gate,shift,scale,mlp_gate,_ = self._io(
                    vexp,block,v,vf,vmod)
                mixed = mot._mixed_attention(q,k,value,vself)
                v = self._post(block,residual,mixed,gate,shift,scale,mlp_gate,vckv[i],vcmask)
            # Populate the video prefix once, update only the action suffix later.
            empty = k.new_empty(k.shape[0], naction, k.shape[-1])
            video_k.append(torch.cat((k,empty),1))
            video_v.append(torch.cat((value,empty),1))
            if legacy is not None and pos + 1 == pre:
                injection = legacy["video"](v)
        ac = aexp.text_embedding(context)
        ackv = self._context_kv(aexp, ac)
        acmask = mask[:,None,None,:]
        af = aexp.get_freqs(naction)
        from looped_wam.transformer.wan_video_dit import sinusoidal_embedding_1d
        ak = (steps, sigma_shift, self.model.infer_action_scheduler.shift,
                  self.model.infer_action_scheduler.num_train_timesteps, noise.device, noise.dtype)
        constants = self.action_constants.get(ak)
        if constants is None:
            timesteps,deltas = m.infer_action_scheduler.build_inference_schedule(
                steps,noise.device,noise.dtype,shift_override=sigma_shift)
            mods = tuple(aexp.time_projection(aexp.time_embedding(
                sinusoidal_embedding_1d(aexp.freq_dim,t.unsqueeze(0)))).unflatten(1,(6,aexp.hidden_dim))
                for t in timesteps)
            constants = tuple(zip(mods,deltas))
            self.action_constants[ak] = constants
            if len(self.action_constants) > self.max_graphs:
                self.action_constants.popitem(last=False)
        self.action_constants.move_to_end(ak)
        action = noise
        for tm,delta in constants:
            x = aexp.action_encoder(action)
            injection = legacy["action"](x) if legacy is not None and pre == 0 else None
            for pos,i in enumerate(plan):
                if injection is not None and i == pre and pos > pre:
                    x = x + injection
                block = aexp.blocks[i]
                q,k,value,residual,gate,shift,scale,mlp_gate,_ = self._io(
                    aexp,block,x,af,tm)
                video_k[pos][:,nvideo:].copy_(k)
                video_v[pos][:,nvideo:].copy_(value)
                mixed = mot._mixed_attention(q,video_k[pos],video_v[pos],aself)
                x = self._post(block,residual,mixed,gate,shift,scale,mlp_gate,ackv[i],acmask)
                if legacy is not None and pos + 1 == pre:
                    injection = legacy["action"](x)
            action = m.infer_action_scheduler.step(aexp.post(x),delta,action)
        return action

    @torch.inference_mode()
    def __call__(self, latent, context, mask, noise, steps, sigma_shift=None, geometry=None):
        if self.model.training or torch.is_grad_enabled():
            raise RuntimeError("LoopActionRuntime requires eval and inference mode")
        if latent.shape[2] != 1 or hasattr(self.model, "native_config"):
            raise ValueError("Optimized runtime supports the released single-frame canvas model")
        if self.mode == "eager":
            return self._forward(latent,context,mask,noise,steps,sigma_shift,geometry)
        if latent.device.type != "cuda":
            raise ValueError("CUDA graph mode requires CUDA")
        inputs = (latent,context,mask,noise) + (() if geometry is None else (geometry,))
        key = (self.model.mot.inference_loops,steps,sigma_shift,
               self.model.infer_action_scheduler.shift,
               self.model.infer_action_scheduler.num_train_timesteps,
               torch.cuda.current_stream(latent.device).cuda_stream,
               tuple((tuple(x.shape),x.dtype,x.device) for x in inputs))
        entry = self.graphs.get(key)
        if entry is None:
            self.misses += 1
            if len(self.graphs) >= self.max_graphs:
                self.graphs.popitem(last=False)
            start = time.perf_counter()
            static = tuple(x.clone() for x in inputs)
            geo = None if geometry is None else static[4]
            stream = torch.cuda.Stream(device=latent.device)
            stream.wait_stream(torch.cuda.current_stream(latent.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    output = self._forward(*static[:4],steps,sigma_shift,geo)
            torch.cuda.current_stream(latent.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                output = self._forward(*static[:4],steps,sigma_shift,geo)
            # Graphs capture pointers to constants allocated before capture.
            # Own them even if another shape evicts their lookup-cache entries.
            vk = (tuple(latent.shape), latent.device, latent.dtype)
            ak = (steps, sigma_shift, self.model.infer_action_scheduler.shift,
                  self.model.infer_action_scheduler.num_train_timesteps, noise.device, noise.dtype)
            entry = (graph, static, output, self.video_constants[vk], self.action_constants[ak])
            self.graphs[key] = entry
            self.capture_seconds[str(key)] = time.perf_counter()-start
        else:
            self.hits += 1
            self.graphs.move_to_end(key)
            for dst,src in zip(entry[1],inputs):
                dst.copy_(src)
        entry[0].replay()
        # A caller can retain this output across subsequent graph replays.
        return entry[2].clone()


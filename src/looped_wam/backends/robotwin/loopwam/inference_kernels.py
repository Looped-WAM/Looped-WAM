"""Optional exact-rounding pointwise Triton kernels (no precision reduction)."""
import os
from pathlib import Path
os.environ.setdefault("TRITON_CACHE_DIR",str(Path(__file__).resolve().parents[2]/".runtime"/"triton"))
import torch
import triton
import triton.language as tl

@triton.jit
def _mod(X,S,C,Y,N:tl.constexpr,D:tl.constexpr,SD:tl.constexpr,B:tl.constexpr):
    idx=tl.program_id(0)*B+tl.arange(0,B)
    dtype=Y.dtype.element_ty
    x=tl.load(X+idx,idx<N,0).to(tl.float32)
    # Modulation can be per token or broadcast per batch.
    j=idx%SD
    shift=tl.load(S+j,idx<N,0).to(tl.float32)
    scale=tl.load(C+j,idx<N,0).to(tl.float32)
    a=(1.+scale).to(dtype).to(tl.float32)
    b=(x*a).to(dtype).to(tl.float32)
    tl.store(Y+idx,b+shift,idx<N)

@triton.jit
def _gate(X,G,R,Y,N:tl.constexpr,GD:tl.constexpr,B:tl.constexpr):
    idx=tl.program_id(0)*B+tl.arange(0,B)
    dtype=Y.dtype.element_ty
    x=tl.load(X+idx,idx<N,0).to(tl.float32)
    g=tl.load(G+idx%GD,idx<N,0).to(tl.float32)
    r=tl.load(R+idx,idx<N,0).to(tl.float32)
    prod=(g*r).to(dtype).to(tl.float32)
    tl.store(Y+idx,x+prod,idx<N)

def modulate(x,shift,scale):
    # This runtime uses B=1; reject incompatible broadcast patterns.
    if x.dtype not in (torch.bfloat16,torch.float16,torch.float32) or shift.dtype != x.dtype or scale.dtype != x.dtype or not (x.is_contiguous() and shift.is_contiguous() and scale.is_contiguous()):
        return x*(1+scale)+shift
    if shift.numel() not in (x.shape[-1],x.numel()):
        return x*(1+scale)+shift
    out=torch.empty_like(x)
    _mod[(triton.cdiv(x.numel(),256),)](x,shift,scale,out,x.numel(),x.shape[-1],shift.numel(),256,enable_fp_fusion=False)
    return out

def gate(x,g,r):
    if x.dtype not in (torch.bfloat16,torch.float16,torch.float32) or g.dtype != x.dtype or r.dtype != x.dtype or not (x.is_contiguous() and g.is_contiguous() and r.is_contiguous()) or g.numel() not in (x.shape[-1],x.numel()):
        return x+g*r
    out=torch.empty_like(x)
    _gate[(triton.cdiv(x.numel(),256),)](x,g,r,out,x.numel(),g.numel(),256,enable_fp_fusion=False)
    return out

@triton.jit
def _square(X,Y,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(X+i,i<N,0).to(tl.float32)
    tl.store(Y+i,x*x,i<N)

@triton.jit
def _rms_finish(X,M,W,Y,N:tl.constexpr,D:tl.constexpr,EPS:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(X+i,i<N,0).to(tl.float32)
    mean=tl.load(M+i//D,i<N,0)
    factor=tl.rsqrt(mean+EPS)
    norm=(x*factor).to(Y.dtype.element_ty).to(tl.float32)
    weight=tl.load(W+i%D,i<N,0).to(tl.float32)
    tl.store(Y+i,norm*weight,i<N)

def rms(module,x):
    if x.dtype not in (torch.bfloat16,torch.float16) or module.weight.dtype != x.dtype or not x.is_contiguous():
        return module(x)
    # Keep PyTorch's reduction order and BF16 rounding boundary.
    squared=torch.empty_like(x,dtype=torch.float32)
    _square[(triton.cdiv(x.numel(),256),)](x,squared,x.numel(),256,enable_fp_fusion=False)
    mean=squared.mean(dim=-1,keepdim=True)
    out=torch.empty_like(x)
    _rms_finish[(triton.cdiv(x.numel(),256),)](x,mean,module.weight,out,x.numel(),x.shape[-1],module.eps,256,enable_fp_fusion=False)
    return out


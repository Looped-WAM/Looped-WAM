"""The native-delta EEF10 contract used by this run's cached training data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize


def _finite(value,width):
    value=np.asarray(value,dtype=np.float32)
    if value.shape[-1:]!=(width,) or not np.isfinite(value).all():
        raise ValueError(f"Expected finite (...,{width}) values, got {value.shape}")
    return value


def preprocess_cameras(main,wrist,*,source):
    """CPU float32 /255 -> bilinear antialias resize -> [-1,1] -> BF16.

    Dataset videos are already oriented. Raw LIBERO render buffers require one
    180-degree rotation. Never crop, swap cameras, or resize after concatenation.
    """
    if source not in ("dataset","libero"):
        raise ValueError("Declare image source as dataset or libero")
    output=[]
    for image in (main,wrist):
        image=np.asarray(image)
        if image.dtype!=np.uint8 or image.shape!=(256,256,3):
            raise ValueError(f"Expected RGB uint8 [256,256,3], got {image.shape}/{image.dtype}")
        if source=="libero":image=image[::-1,::-1]
        value=torch.from_numpy(np.ascontiguousarray(image)).permute(2,0,1).unsqueeze(0).float().div(255.)
        value=resize(value,[224,224],interpolation=InterpolationMode.BILINEAR,antialias=True)
        output.append(value.sub(.5).div(.5).to(torch.bfloat16))
    return torch.cat(output,dim=-1).contiguous() # [1,3,224,448]


def quat_xyzw_to_rot6d(quat):
    q=np.asarray(quat,dtype=np.float64)
    if q.shape[-1:]!=(4,) or not np.isfinite(q).all():raise ValueError("Invalid xyzw quaternion")
    norm=np.linalg.norm(q,axis=-1,keepdims=True)
    if np.any(norm<1e-8):raise ValueError("Zero-length quaternion")
    q=q/norm
    x,y,z,w=np.moveaxis(q,-1,0)
    c0=np.stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)],axis=-1)
    c1=np.stack([2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)],axis=-1)
    return np.concatenate([c0,c1],axis=-1).astype(np.float32)


def rot6d_to_matrix(value):
    value=_finite(value,6).astype(np.float64)
    a,b=value[...,:3],value[...,3:]
    an=np.linalg.norm(a,axis=-1,keepdims=True)
    first=np.where(an>1e-8,a/np.maximum(an,1e-8),np.array([1.,0.,0.]))
    second=b-(first*b).sum(axis=-1,keepdims=True)*first
    bn=np.linalg.norm(second,axis=-1,keepdims=True)
    basis=np.eye(3)[np.argmin(np.abs(first),axis=-1)]
    fallback=basis-(basis*first).sum(axis=-1,keepdims=True)*first
    fallback/=np.linalg.norm(fallback,axis=-1,keepdims=True)
    second=np.where(bn>1e-8,second/np.maximum(bn,1e-8),fallback)
    return np.stack([first,second,np.cross(first,second)],axis=-1)


def observation_state10(obs):
    pos=_finite(obs["robot0_eef_pos"],3)
    quat=np.asarray(obs["robot0_eef_quat"])
    qpos=_finite(obs["robot0_gripper_qpos"],2)
    if pos.shape!=(3,) or quat.shape!=(4,) or qpos.shape!=(2,):
        raise ValueError("Expected a single LIBERO observation")
    grip=np.asarray([np.clip(2.*float(qpos[0]-qpos[1])/.08-1.,-1.,1.)],np.float32)
    return np.concatenate([pos,quat_xyzw_to_rot6d(quat),grip]).astype(np.float32)


def native7_to_eef10(action):
    action=_finite(action,7)
    shape=action.shape[:-1]
    matrix=Rotation.from_rotvec(action[...,3:6].reshape(-1,3)).as_matrix().reshape(*shape,3,3)
    six=np.concatenate([matrix[..., :,0],matrix[..., :,1]],axis=-1)
    return np.concatenate([action[...,:3],six,-action[...,-1:]],axis=-1).astype(np.float32)


def state8_to_state10(state):
    """Lerobot 8D: xyz + rotvec + gripper qpos pair -> xyz + rot6d + open-scale."""
    state = np.asarray(state, dtype=np.float32)
    if state.shape[-1] != 8:
        raise ValueError(f"Expected 8-D LIBERO state, got {state.shape}")
    dummy = np.concatenate([state[..., :6], state[..., 6:7]], axis=-1)
    eef = native7_to_eef10(dummy)
    q0, q1 = state[..., 6], state[..., 7]
    grip = np.clip(2.0 * (q0 - q1) / 0.08 - 1.0, -1.0, 1.0).astype(np.float32)
    eef[..., -1] = grip
    return eef


def eef10_to_native7(action,*,clip=True):
    """Decode native delta commands; no absolute pose composition or OSC gain."""
    action=_finite(action,10)
    shape=action.shape[:-1]
    rotation=Rotation.from_matrix(rot6d_to_matrix(action[...,3:9]).reshape(-1,3,3))
    rotvec=rotation.as_rotvec().reshape(*shape,3).astype(np.float32)
    output=np.concatenate([action[...,:3],rotvec,-action[...,-1:]],axis=-1).astype(np.float32)
    return np.clip(output,-1.,1.) if clip else output


def read_eef_stats(path):
    path = Path(path)
    if path.suffix == ".npy":
        # Archived LIBERO statistics use a trusted NumPy dictionary.
        return np.load(path, allow_pickle=True).item()
    return json.loads(path.read_text())


class EEFNormalizer:
    def __init__(self,stats):
        self.stats={}
        for key in ("eef","eef_state"):
            block=stats[key]
            if block.get("gripper_convention")!="minus1_closed_plus1_open":
                raise ValueError("Different gripper convention")
            lo,hi=(_finite(block[k],10).copy() for k in ("min","max"))
            if lo.shape!=(10,) or hi.shape!=(10,) or np.any(lo>hi):raise ValueError("Invalid statistics")
            # The training reader forcibly keeps rotation dimensions unchanged.
            lo[3:9]=-1.;hi[3:9]=1.
            self.stats[key]=(lo,np.maximum(hi-lo,1e-6))

    def normalize(self,value,*,state=False):
        value=_finite(value,10)
        lo,scale=self.stats["eef_state" if state else "eef"]
        result=np.array(np.clip(((value-lo)/scale)*2.-1.,-1.,1.),np.float32,copy=True)
        result[...,3:9]=value[...,3:9]
        return result

    def denormalize(self,value,*,state=False):
        value=_finite(value,10)
        lo,scale=self.stats["eef_state" if state else "eef"]
        result=np.array((value+1.)/2.*scale+lo,np.float32,copy=True)
        result[...,3:9]=value[...,3:9]
        return result

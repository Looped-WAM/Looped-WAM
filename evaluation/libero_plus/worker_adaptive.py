import argparse
import datetime
import fcntl
import json
import os
import pathlib
import time

from common import ENVIRONMENT_SEED, OFFICIAL_STEPS, POLICY_SEED, load_policy, pin_libero, selection, setup

setup()
repo=pathlib.Path(os.environ['LOOPWAM_LIBERO_ROOT'])
pin_libero(repo)
import torch
import looped_wam.backends.libero_plus.loopwam.inference as infer
from looped_wam.recurrence import DEFAULT_LOOP_LAYERS
GATE=os.environ['LOOPWAM_GATE']
import looped_wam_gate.libero_gate_policy as gp
from looped_wam_gate.libero_gate_policy import GatedLiberoPolicy
from looped_wam_gate.loop_runner import model_loop_layers
from looped_wam.backends.libero_plus.loopwam.text import PlusText
PRIOR_L=17349430196.502163
p=argparse.ArgumentParser()
p.add_argument('--loops',type=int,choices=[1,2,3,4,5],required=True)
p.add_argument('--rank',type=int,default=0)
p.add_argument('--world',type=int,default=8)
p.add_argument('--smoke',action='store_true')
p.add_argument('--index-start',type=int,default=0)
p.add_argument('--index-end',type=int,default=0)
p.add_argument('--flops',choices=['calib','counter','none'],default='calib')
a=p.parse_args()
assert a.loops==4,'Gated policy is fixed at 4 loops'
torch.set_num_threads(2)
root=pathlib.Path(os.environ['LOOPWAM_RUN_DIR']);root.mkdir(parents=True,exist_ok=True)
lock=(root/f'worker{a.rank}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
policy=load_policy(os.environ['LOOPWAM_CHECKPOINT'], os.environ['LOOPWAM_LIBERO_ASSETS'], 'adaptive', GATE)
if a.flops == 'calib' and model_loop_layers(policy.model.mot) != DEFAULT_LOOP_LAYERS:
    p.error("The FLOPs calibration is for the released 5/5/5 model. Use --flops counter or --flops none.")
policy.contract.text=PlusText(policy.contract, root/'text_cache_bf16_128', pathlib.Path(os.environ['LOOPWAM_WAN_ROOT']))
CAL={'l':PRIOR_L,'l_verified':False}
case_state={'first':False,'P':None,'f_first':None,'D_first':None}
forward_records=[]
_orig_infer=gp.infer_gated_action_latents
def _count_call(args,kw):
    from torch.utils.flop_counter import FlopCounterMode
    cpu_state=torch.random.get_rng_state()
    cuda_states=torch.cuda.get_rng_state_all()
    try:
        with FlopCounterMode(display=False) as fc:
            res=_orig_infer(*args,**kw)
        return res,int(fc.get_total_flops())
    finally:
        torch.random.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_states)
def _infer_measured(model,gate,first_latents,context,context_mask,normalized_proprio,*,nfe,seed,threshold):
    args=(model,gate,first_latents,context,context_mask,normalized_proprio)
    kw=dict(nfe=nfe,seed=seed,threshold=threshold)
    t0=time.perf_counter();action,depths=_orig_infer(*args,**kw);dt=time.perf_counter()-t0
    depths=[int(x) for x in depths];D=sum(depths)
    flops=None;src=None;st=case_state
    if a.flops=='counter':
        _,f=_count_call(args,kw);flops=f;src='measured'
    elif a.flops=='calib':
        if not st['first']:
            _,f=_count_call(args,kw)
            st['first']=True;st['f_first']=f;st['D_first']=D;st['P']=f-D*CAL['l']
            flops=f;src='measured'
        elif (not CAL['l_verified']) and D!=st['D_first']:
            _,f=_count_call(args,kw)
            l_est=(f-st['f_first'])/(D-st['D_first'])
            if abs(l_est-CAL['l'])/CAL['l']<0.02:
                CAL['l']=l_est;CAL['l_verified']=True;st['P']=st['f_first']-st['D_first']*CAL['l']
            flops=f;src='measured_verify'
        else:
            flops=st['P']+D*CAL['l'];src='derived'
    forward_records.append({'i':len(forward_records),'latency_s':dt,'flops_backbone':flops,'flops_source':src,'D_total':D,'nfe_steps':len(depths),'depths':depths,'replans':int(policy.replans)})
    return action,depths
gp.infer_gated_action_latents=_infer_measured
from reference_evaluator import CaseRunner, configure_libero, run_task

jobs = selection()["jobs"]
benchmark, Env, versions = configure_libero(repo, root / f"worker{a.rank}_runtime")
runner = CaseRunner(benchmark)
completed=0;successes=0
def reset_case():
    case_state.update(first=False,P=None,f_first=None,D_first=None)
    forward_records.clear()
for index,job in enumerate(jobs):
    if index<a.index_start or (a.index_end and index>=a.index_end):continue
    if a.smoke and index!=a.index_start:continue
    if not a.smoke and index%a.world!=a.rank:continue
    case=f"{job['suite']}/task-{job['task_id']:04d}"
    dest=root/('smoke' if a.smoke else 'cases')/job['suite']/f"task-{job['task_id']:04d}"
    result=dest/'certified_result.json'
    if result.exists():
        old=json.loads(result.read_text())
        if old.get('original_protocol', {}).get('policy_seed') != POLICY_SEED:
            raise ValueError(f'{case}: stored result predates policy seed separation. Use a new output directory.')
        completed+=1;successes+=old['success'];continue
    reset_case()
    report = run_task(policy, runner, Env, versions, libero_root=repo, output=dest, job=job,
                      seed=ENVIRONMENT_SEED, policy_seed=POLICY_SEED)
    trial=report['trials'][0]
    fw=[{'i':r['i'],'latency_s':r['latency_s'],'flops_backbone':r['flops_backbone'],'flops_source':r['flops_source'],'D_total':r['D_total'],'nfe_steps':r['nfe_steps'],'depths':r['depths'],'replans':r['replans']} for r in forward_records]
    depths_flat=[d for r in forward_records for d in r['depths']]
    hist={}
    for d in depths_flat:hist[str(d)]=hist.get(str(d),0)+1
    fl=[r['flops_backbone'] for r in forward_records if r['flops_backbone'] is not None]
    lat=[r['latency_s'] for r in forward_records]
    record={'case_id':case,'selection_index':index,'checkpoint_step':policy.checkpoint_step,'benchmark':'plus','model':'Looped-WAM-Gate','gate_checkpoint':GATE,'gate_step':policy.gate_step,'gate_threshold':0.5,'paired_quarter_case':job['paired_quarter_case'],'action_horizon':32,'replan_steps':10,'loops':a.loops,'max_loops':4,'nfe':10,'action_backend':'gate','reference_video_reuse':False,'policy_seed':POLICY_SEED,'environment_seed':ENVIRONMENT_SEED,'initial_state_id':0,'prompt':job['prompt'],'category':job['category'],'difficulty':job['difficulty'],'suite':job['suite'],'success':trial['success'],'steps':trial['steps'],'max_steps':OFFICIAL_STEPS[job['suite']],'settle_steps':10,'replans':trial['replans'],'wall_seconds':trial['wall_seconds'],'gate_depth_mean':(sum(depths_flat)/len(depths_flat) if depths_flat else None),'gate_depth_hist':hist,'forward_latency_mean_s':(sum(lat)/len(lat) if lat else None),'forward_latency_sum_s':(sum(lat) if lat else None),'forward_flops_backbone_mean':(sum(fl)/len(fl) if fl else None),'forward_flops_backbone_sum':(sum(fl) if fl else None),'forwards':fw,'flops_mode':a.flops,'flops_calib':{'P_case':case_state['P'],'l_per_loop':CAL['l'],'l_verified':CAL['l_verified']},'timing_boundary':'backbone-only prefill KV + action-expert denoise; excludes image preprocess, VAE encode, text encode, input H2D','flops_boundary':'FlopCounterMode over infer_gated_action_latents (Action Expert + video-conditioning KV); excludes VAE/T5','original_protocol':report['protocol'],'finished_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    tmp=result.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2));os.replace(tmp,result)
    completed+=1;successes+=record['success']
    (root/f'worker{a.rank}.json').write_text(json.dumps({'completed':completed,'successes':successes,'case':case,'updated_at':record['finished_at']}))
    print(json.dumps({'rank':a.rank,'case':case,'completed':completed,'successes':successes,'steps':record['steps'],'depth_mean':record['gate_depth_mean'],'lat_mean':record['forward_latency_mean_s'],'flops_mean':record['forward_flops_backbone_mean']}),flush=True)
    if a.smoke:break
print('WORKER_COMPLETE',a.rank,completed,successes,flush=True)

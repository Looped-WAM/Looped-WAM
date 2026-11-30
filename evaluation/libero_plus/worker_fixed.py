import argparse
import datetime
import fcntl
import json
import os
import pathlib

from common import ENVIRONMENT_SEED, OFFICIAL_STEPS, POLICY_SEED, load_policy, pin_libero, selection, setup

setup()
repo=pathlib.Path(os.environ['LOOPWAM_LIBERO_ROOT'])
pin_libero(repo)
import torch
import looped_wam.backends.libero_plus.loopwam.inference as infer
from reference_extensions import enable_fifth_loop,install_reference_video_reuse
from looped_wam.backends.libero_plus.loopwam.text import PlusText
p=argparse.ArgumentParser();p.add_argument('--loops',type=int,choices=[1,2,3,4,5],required=True);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=8);p.add_argument('--smoke',action='store_true');p.add_argument('--index-start',type=int,default=0);p.add_argument('--index-end',type=int,default=0);a=p.parse_args()
torch.set_num_threads(2)
root=pathlib.Path(os.environ['LOOPWAM_RUN_DIR']);root.mkdir(parents=True,exist_ok=True)
lock=(root/f'worker{a.rank}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
policy=load_policy(os.environ['LOOPWAM_CHECKPOINT'], os.environ['LOOPWAM_LIBERO_ASSETS'], 'fixed')
if a.loops==5:enable_fifth_loop(policy.model.mot)
policy.loops=a.loops;policy.contract.text=PlusText(policy.contract, root/'text_cache_bf16_128', pathlib.Path(os.environ['LOOPWAM_WAN_ROOT']))
if policy.inference=='baseline':install_reference_video_reuse(infer)
from reference_evaluator import CaseRunner, configure_libero, run_task

jobs = selection()["jobs"]
benchmark, Env, versions = configure_libero(repo, root / f"worker{a.rank}_runtime")
runner = CaseRunner(benchmark)
completed=0;successes=0
for index,job in enumerate(jobs):
    if index<a.index_start or (a.index_end and index>=a.index_end):continue
    if a.smoke and index!=a.index_start:continue
    if not a.smoke and index%a.world!=a.rank:continue
    case=f"{job['suite']}/task-{job['task_id']:04d}"
    dest=root/('smoke' if a.smoke else 'cases')/job['suite']/f"task-{job['task_id']:04d}"
    result=dest/'certified_result.json'
    if result.exists():
        old=json.loads(result.read_text())
        completed+=1;successes+=old['success'];continue
    report = run_task(policy, runner, Env, versions, libero_root=repo, output=dest, job=job,
                      seed=ENVIRONMENT_SEED, policy_seed=POLICY_SEED)
    trial=report['trials'][0];record={'case_id':case,'selection_index':index,'checkpoint_step':policy.checkpoint_step,'benchmark':'plus','model':'Looped-WAM','paired_quarter_case':job['paired_quarter_case'],'action_horizon':32,'replan_steps':10,'loops':a.loops,'nfe':10,'action_backend':'reference','inference':policy.inference,'reference_video_reuse':policy.inference=='baseline','policy_seed':POLICY_SEED,'environment_seed':ENVIRONMENT_SEED,'initial_state_id':0,'prompt':job['prompt'],'category':job['category'],'difficulty':job['difficulty'],'suite':job['suite'],'success':trial['success'],'steps':trial['steps'],'max_steps':OFFICIAL_STEPS[job['suite']],'settle_steps':10,'original_protocol':report['protocol'],'finished_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    tmp=result.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2));os.replace(tmp,result)
    completed+=1;successes+=record['success']
    (root/f'worker{a.rank}.json').write_text(json.dumps({'completed':completed,'successes':successes,'case':case,'updated_at':record['finished_at']}))
    print(json.dumps({'rank':a.rank,'case':case,'completed':completed,'successes':successes}),flush=True)
    if a.smoke:break
print('WORKER_COMPLETE',a.rank,completed,successes,flush=True)

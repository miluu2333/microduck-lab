"""Paired flat-screening benchmark. Never used as evidence of a valid Unity lap."""
from pathlib import Path
import argparse, json, math
from dataclasses import asdict
import torch
import numpy as np
import roller_env as re
import roller_course as rc
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends

HERE=Path(__file__).resolve().parent
CASES=[('stand',0.,0),('straight',.5,0),('straight',.6,0),('heading',.5,1),('heading',.5,-1),('coast',.5,0)]

def plans(n,device):
    groups=[rc.forced_plan(n,device,mode=m,level=l,amp_deg=15,sign=s) for m,l,s in CASES]
    return rc.Plan(**{k:torch.cat([getattr(g,k) for g in groups]) for k in vars(groups[0])})

@torch.inference_mode()
def trial(env,wrapper,runner,ck,n,steps,seed):
    if ck.suffix=='.onnx': runner.import_onnx_actor(ck)
    else:
        saved=torch.load(ck,map_location=env.device,weights_only=False)
        runner.alg.actor.load_state_dict(saved['actor_state_dict'])
    actor=runner.alg.actor.eval()
    env.seed(seed)
    term=env.command_manager.get_term('roller')
    term.force_plan(plans(n,env.device))
    wrapper.reset()
    d=env.scene['robot'].data
    initial=d.root_link_pos_w[:,:2].clone()
    yaw=term._yaw().clone()
    rows=[]
    for i in range(steps):
        obs=env.observation_manager.compute_group('actor')
        action=actor.mlp(actor.obs_normalizer(obs))
        _,_,done,_=wrapper.step(action)
        pos=d.root_link_pos_w[:,:2]-initial
        x=pos[:,0]*yaw.cos()+pos[:,1]*yaw.sin()
        y=pos[:,1]*yaw.cos()-pos[:,0]*yaw.sin()
        rows.append(torch.stack([x,y,rc.wrap(term._yaw()-yaw),done.float().flatten(),d.root_link_lin_vel_b[:,0],term.vel_command_b[:,0],term.vel_command_b[:,2]],dim=1))
    result=torch.stack(rows).cpu().numpy()
    assert np.isfinite(result).all()
    return result

def score(a,n):
    summary=[]
    for i,(mode,drive,sign) in enumerate(CASES):
        b=a[:,i*n:(i+1)*n]; ok=~b[:,:,3].astype(bool).any(0)
        x=b[-1,:,0]; avg=x/(len(b)*.02)
        def med(v): return round(float(np.median(v[ok])),4) if ok.any() else None
        row=dict(mode=mode,drive=drive,sign=sign,survived=int(ok.sum()),n=n,
                 forward_m=med(x),median_live_mps=med(avg),median_all_failed_as_zero_mps=round(float(np.median(np.where(ok,avg,0))),4),
                 drift_abs_m=med(abs(b[-1,:,1])),final_second_mps=med(x-b[-51,:,0]))
        if sign:
            err=(np.rad2deg(b[100:,:,2])*sign-15+180)%360-180
            over=np.maximum(0,err.max(0)); band=np.abs(err)<=3
            holds=np.lib.stride_tricks.sliding_window_view(band,20,axis=0).all(-1)
            row.update(overshoot_deg=med(over),mae_deg=med(abs(err[-50:]).mean(0)),pass_step=int((ok & (over<=5) & holds[:50].any(0) & (x>.1)).sum()))
        if mode=='coast': row['stop_distance_m']=med(np.linalg.norm(np.diff(b[99:,:,:2],axis=0),axis=-1).sum(0))
        summary.append(row)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('checkpoints',type=Path,nargs='+');p.add_argument('--trials',type=int,default=10);p.add_argument('--steps',type=int,default=300);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=4715);args=p.parse_args()
    configure_torch_backends(); torch.set_num_threads(2)
    cfg=re.make_cfg(play=True,stage='angle');cfg.seed=args.seed; cfg.scene.num_envs=len(CASES)*args.trials;cfg.episode_length_s=max(12.,.02*args.steps+2.)
    cfg.commands['roller'].resampling_time_range=(cfg.episode_length_s,)*2
    env=ManagerBasedRlEnv(cfg,device='cuda:0');agent=re.runner_cfg();wr=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions);runner=re.RollerRunner(wr,asdict(agent),device=env.device)
    report={'scope':'flat screening, not Unity','steps':args.steps,'seed':args.seed,'models':{}}
    try:
        for i,ck in enumerate([HERE.parents[3]/'04_预训练策略/roller.onnx']+args.checkpoints):
            a=trial(env,wr,runner,ck,args.trials,args.steps,args.seed)
            summary=score(a,args.trials); report['models'][str(ck)]=summary
            np.savez_compressed(args.out.with_suffix(f'.{i}.npz'),trace=a)
            args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
            print(ck,summary,flush=True)
    finally: env.close()
if __name__=='__main__':main()

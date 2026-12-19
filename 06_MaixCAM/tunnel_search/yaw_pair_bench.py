"""Paired, 24-tick counterfactual at a recorded walking onset. Simulation only."""
import argparse
import copy
import json
import math
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from corridor_policy import wrap
from physical_body import Body
from two_branch_search import trial


def clone(body):
    duplicate=copy.copy(body)
    duplicate.d=mj.MjData(body.m)
    mj.mj_copyData(duplicate.d,body.m,body.d)
    duplicate.last=body.last.copy()
    duplicate.log=[];duplicate.poses=[]
    return duplicate


def bench(reference,out):
    out.mkdir(parents=True,exist_ok=False)
    events=json.loads((reference/'branch/events.json').read_text())
    ticks=[e['tick'] for e in events if e['event']=='home_return_walk']
    if len(ticks)!=24 or ticks!=list(range(ticks[0],ticks[0]+24)):
        raise ValueError('Expected the uninterrupted v6 24-tick reference burst.')
    with np.load(reference/'trajectory.npz') as tr:
        original_q=tr['qpos'][ticks[0]-1:ticks[-1]].copy()
    tick=Body.tick
    seed=None;commands=[];report={}
    def observe(body,kind='walk',vx=0.,wz=0.,**kw):
        nonlocal seed
        n=len(body.log)+1
        if n==ticks[0]:seed=clone(body)
        if ticks[0]<=n<=ticks[-1]:
            if kind!='walk':raise ValueError('Reference onset did not reproduce.')
            commands.append((vx,wz,copy.deepcopy(kw)))
        result=tick(body,kind,vx,wz,**kw)
        if n==ticks[-1]:
            live=np.array(body.poses[-24:])
            ref_error=float(np.max(abs(live-original_q)))
            if ref_error>1e-8:raise ValueError(f'Original trajectory mismatch: {ref_error}')
            state_spec=mj.mjtState.mjSTATE_INTEGRATION
            state=np.empty(mj.mj_stateSize(seed.m,state_spec))
            mj.mj_getState(seed.m,seed.d,state,state_spec)
            np.savez_compressed(out/'walk_onset.npz',state=state,last=seed.last,
                                ctrl_wz=[w for _,w,_ in commands],vx=[v for v,_,_ in commands],
                                head_command=[o['head_command'] for _,_,o in commands],
                                head_targets=[o['head_targets'] for _,_,o in commands],
                                reference_qpos=live)
            for name,constant,speed in [('replay',None,None),('negative',-.6,None),
                                        ('neutral',0.,None),('positive',.6,None),
                                        ('slow09',None,.09),('slow06',None,.06)]:
                sim=clone(seed);start=sim.sample()['heading'];trace=[]
                xy=sim.d.qpos[:2].copy()
                for i,(v,w,options) in enumerate(commands):
                    if i:mj.mj_forward(sim.m,sim.d)
                    s=tick(sim,'walk',v if speed is None else speed,w if constant is None else constant,**options)
                    trace.append(dict(step=i+1,delta_deg=math.degrees(wrap(s['heading']-start)),
                                      homeward_cm=float(100*(xy[0]-sim.d.qpos[0])),vx=s['vx'],
                                      command=s['wz'],feet=s['feet'],gyro_z=s['gyro_avg'][2],up=s['up']))
                if name=='replay':
                    error=float(np.max(abs(np.array(sim.poses)-live)))
                    if error>1e-8:raise ValueError(f'Cloned state did not reproduce live burst: {error}')
                    report.update(reference_max_qpos_error=ref_error,replay_max_qpos_error=error)
                report[name]=trace
            report.update(onset=ticks[0],hz=50,fixture='A',head_targets='identical recorded sequence')
            (out/'paired_response.json').write_text(json.dumps(report,indent=2)+'\n')
        return result
    with patch.object(Body,'tick',observe):
        status=trial(out/'continuous','A')
    if not report or status!=json.loads((reference/'result.json').read_text())['reason']:
        raise ValueError('Baseline did not reproduce reference termination.')
    print(status,{k:round(report[k][-1]['delta_deg'],3) for k in ('negative','neutral','positive')},
          report['replay_max_qpos_error'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();bench(a.reference,a.out)

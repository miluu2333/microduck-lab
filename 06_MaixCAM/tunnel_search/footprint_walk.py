"""Short free-base trial, fresh footprint evidence before every commanded walk tick."""
import argparse
import copy
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from balanced_stance import BalancedStance
from brake_controller import stop
from footprint_gaze import live_measure
from mount_bench import Bench
from physical_body import Body


def trial(out, barrier=False, dropout=False, *, feedback=False, horizon=150, compare=False, brake='baseline',speed=.15):
    if not 1<=horizon<=600:raise ValueError('horizon outside benchmark range')
    if not 0<speed<=.18:raise ValueError('speed outside benchmark range')
    out.mkdir(parents=True,exist_ok=False)
    cam=Bench(None,obstacle=barrier);b=Body(cam.m);cam.d=b.d
    try:
        goal=np.deg2rad([20,75,0,0]);ref=b.d.qpos[cam.addr].copy();trim=np.zeros(4)
        support=BalancedStance(b,3,.05,10)
        origin=b.d.qpos[:2].copy();rows=[];ready=0;walks=0;reason='gaze_timeout'
        attitude=np.array([1.,0.,0.,0.])
        for i in range(250+horizon):
            # Refresh derived kinematics at qpos after the previous integration.
            mj.mj_forward(b.m,b.d)
            walking=ready>=6
            w,x,y,z=attitude
            yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            wz=float(np.clip(-3*yaw-.12*b.d.sensor('imu_ang_vel').data[2],-.6,.6)) if walking and feedback else 0.
            if walking:
                v=live_measure(cam)
                if dropout and walks==4:v=dict(state='unknown',cells=0,obstacle_pixels=0)
                rows.append(dict(tick=i,gyro_yaw=yaw,requested_wz=wz,**v))
                if v['state']!='clear':
                    reason=v['state'];break
                if walks>=horizon:
                    reason='walk_horizon';break
            ref+=np.clip(goal-ref,-.014,.014)
            trim=np.clip(trim+.032*(ref-b.d.qpos[cam.addr]),-.32,.32)
            s=b.tick('walk' if walking else 'pose',speed if walking else 0.,wz,
                     head_command=ref-b.zero[5:9],head_targets=np.clip(ref+trim,*cam.limits.T),
                     stand_ref=None if walking else support.targets(),walking_gaze=walking)
            mj.mju_quatIntegrate(attitude,np.asarray(s['gyro_avg']),.02)
            if walking:walks+=1
            if s['up']<.90 or not .07<s['z']<.18:
                reason='unstable';break
            if not walking:
                if np.linalg.norm(b.d.qpos[:2]-origin)>.08:
                    reason='gaze_drift';break
                ready=ready+1 if np.max(abs(goal-b.d.qpos[cam.addr]))<np.deg2rad(5) and all(s['feet']) else 0
        if compare:
            original=b.d,b.last,b.log,b.poses
            variants=[]
            try:
                for mode in ('baseline','head0.01','head0.03','head0.06','head0.10','head0.20'):
                    b.d=copy.copy(original[0]);b.last=original[1].copy();b.log=[];b.poses=[]
                    variants.append(stop(b,mode))
            finally:b.d,b.last,b.log,b.poses=original
            (out/'brakes.json').write_text(json.dumps(variants,indent=2))
        halt=stop(b,brake)
        result=dict(reason=reason,walk_ticks=walks,checks=rows,halt=halt,feedback=feedback,horizon=horizon,speed=speed,
                    end_xy=b.d.qpos[:2].tolist(),min_up=min(r['up'] for r in b.log))
        (out/'result.json').write_text(json.dumps(result,indent=2))
        np.savez_compressed(out/'trajectory.npz',qpos=b.poses,time=[r['t'] for r in b.log],mode=[r['kind'] for r in b.log])
        print(out.name,reason,walks,halt['result'],flush=True)
    finally:cam.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--feedback',action='store_true');p.add_argument('--speed',type=float,default=.15);p.add_argument('--horizon',type=int,default=150);p.add_argument('--compare',action='store_true');p.add_argument('--brake',choices=['baseline','head0.01','head0.03','head0.06','head0.10','head0.20'],default='baseline');a=p.parse_args()
    for case in ('clear','barrier','dropout'):
        trial(a.out/case,barrier=case=='barrier',dropout=case=='dropout',feedback=a.feedback,horizon=a.horizon,compare=a.compare,brake=a.brake,speed=a.speed)

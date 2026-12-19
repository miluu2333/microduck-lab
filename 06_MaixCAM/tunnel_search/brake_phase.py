"""Paired counterfactual brake tests, XML dynamics only. No robot interface."""
import argparse,copy,json,math
from pathlib import Path
import numpy as np,mujoco as mj
from physical_body import Body
from mount_bench import Bench
from mounted_approach import marker

def states(start,y,phases):
    cam=Bench(None);b=Body(cam.m);cam.d=b.d;b.d.qpos[:2]=[start,y];mj.mj_forward(b.m,b.d)
    ref=b.d.qpos[cam.addr].copy();trim=np.zeros(4);goal=np.deg2rad([35,-36,0,0]);last=None;streak=0;walk=0;steer=0.
    try:
        for i in range(240):
            moving=streak>=2;ref+=np.clip(goal-ref,-.014,.014);trim=np.clip(trim+.032*(ref-b.d.qpos[cam.addr]),-.32,.32)
            s=b.tick('walk' if moving else 'pose',.15 if moving else 0.,steer if moving else 0.,head_command=ref-b.zero[5:9],head_targets=np.clip(ref+trim,*cam.limits.T),walking_gaze=moving)
            if s['up']<.90 or not .07<s['z']<.18:break
            if moving:
                walk+=1
                if walk in phases:
                    yield walk,b,copy.copy(b.d),b.last.copy()
                if walk==max(phases):break
                if walk%2==0:continue
            elif i<100 or i%3:continue
            cam.renderer.update_scene(b.d,camera=cam.cam,scene_option=cam.opt);m=marker(cam.renderer.render(),cam.m.cam_fovy[cam.cam]);code=m and m['code']
            if not moving:
                streak=streak+1 if code and code==last else int(bool(code));last=code
            elif m and code==last:steer=float(np.clip(-(m['u']-95.5)*.004,-.35,.35))
    finally:cam.close()

from brake_controller import stop

def run(out,phases,modes,start=-.23,y=0.):
    out.mkdir(parents=True,exist_ok=False);rows=[];seen=[]
    for tick,b,d,action in states(start,y,phases):
        seen.append(tick);original=b.d;log=b.log;poses=b.poses
        try:
            for mode in modes:
                b.d=copy.copy(d);b.last=action.copy();b.log=[];b.poses=[];r=stop(b,mode);r.update(phase=tick);rows.append(r)
        finally:b.d=original;b.last=action.copy();b.log=log;b.poses=poses
    (out/'results.json').write_text(json.dumps(dict(phases=phases,seen=seen,start=start,y=y,rows=rows),indent=2));print({m:[r['phase'] for r in rows if r['mode']==m and r['result']=='held'] for m in modes},'sampled',seen);return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--phases',type=int,nargs='+',default=[8,17,25,32,37,41,44]);p.add_argument('--modes',nargs='+',default=['baseline','zero4','zero10','zero20','ramp8','ramp16','head0.03','head0.10']);p.add_argument('--start',type=float,default=-.23);p.add_argument('--y',type=float,default=0.);a=p.parse_args();run(a.out,a.phases,a.modes,a.start,a.y)

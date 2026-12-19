"""Replay-only optical audit. Synthetic plane intersections never authorize motion."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from mount_bench import Bench


def masks(cam):
    r=cam.renderer;r.update_scene(cam.d,camera=cam.cam,scene_option=cam.opt)
    r.enable_depth_rendering()
    try:z=r.render().copy()
    finally:r.disable_depth_rendering()
    h,w=z.shape;f=h/2/math.tan(math.radians(cam.m.cam_fovy[cam.cam]/2))
    v,u=np.mgrid[:h,:w]
    rays=np.stack(((u-(w-1)/2)/f,((h-1)/2-v)/f,-np.ones_like(v)),axis=-1)
    body=cam.d.body('trunk_base');a=math.atan2(body.xmat[3],body.xmat[0])
    c,s=math.cos(a),math.sin(a);rot=np.array([[c,s,0],[-s,c,0],[0,0,1]])
    off=rot@(cam.d.cam_xpos[cam.cam]-[*body.xpos[:2],0])
    rays=rays@(rot@cam.d.cam_xmat[cam.cam].reshape(3,3)).T
    def counts(depth,stride):
        x,y,height=(rays[::stride,::stride]*depth[::stride,::stride,None]+off).transpose(2,0,1)
        sub=depth[::stride,::stride]
        valid=(sub>=.04)&(sub<=4)&(abs(height)<=.018)&(x>=.07)&(x<=.25)&(abs(y)<=.17)
        idx=np.minimum(2,((x[valid]-.07)/.06).astype(int))*4+np.minimum(3,((y[valid]+.17)/.085).astype(int))
        return np.bincount(idx,minlength=12).tolist()
    with np.errstate(divide='ignore',invalid='ignore'):
        plane=-off[2]/rays[:,:,2]
    return counts(z,2),counts(z,1),counts(plane,1)


def missing(c):
    return tuple(i for i,n in enumerate(c) if n==0)


def run(d,out):
    out.mkdir(parents=True,exist_ok=False)
    frames=[e for e in json.loads((d/'result.json').read_text())['events'] if e['event']=='floor_recheck']
    with np.load(d/'trajectory.npz') as tr:q=tr['qpos']
    cam=Bench(None);rows=[];candidates=[]
    try:
        for e in frames:
            cam.d.qpos[:]=q[e['tick']-1];mj.mj_forward(cam.m,cam.d)
            a,b,c=masks(cam)
            assert 12-len(missing(a))==e['cells']
            rows.append(dict(tick=e['tick'],stride2=a,full=b,plane=c))
        # Test all three phases with an expanded neck/head grid inside the joint limits.
        ticks=[v['tick'] for v in (frames[0],frames[len(frames)//2],frames[-1])]
        for neck in range(-80,51,10):
            for head in range(-85,86,10):
                minima=[]
                for tick in ticks:
                    cam.d.qpos[:]=q[tick-1];cam.d.qpos[cam.addr]=np.deg2rad([neck,head,0,0]);mj.mj_forward(cam.m,cam.d)
                    a,_,_=masks(cam);minima.append(min(a))
                    if not minima[-1]:break
                if len(minima)==3 and min(minima)>0:candidates.append(dict(neck=neck,head=head,min_samples=min(minima)))
    finally:cam.close()
    summary={k:{str(g):n for g,n in Counter(missing(r[k]) for r in rows).items()} for k in ('stride2','full','plane')}
    candidates.sort(key=lambda c:-c['min_samples'])
    result=dict(samples=len(rows),index='forward row near-to-far * 4 + lateral column right-to-left',
                missing=summary,grid_ticks=ticks,grid_count=14*18,candidates=candidates)
    (out/'frames.json').write_text(json.dumps(rows));(out/'report.json').write_text(json.dumps(result,indent=2))
    print(summary,candidates[:6])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();run(a.input,a.out)

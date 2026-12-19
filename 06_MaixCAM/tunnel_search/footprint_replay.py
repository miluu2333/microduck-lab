"""Replay only: body-centred, gravity-aligned footprint; perfect simulated extrinsics."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from depth_frame import Calibration, assess
from mount_bench import Bench


def footprint(depth, focal, optical_axes, offset):
    """Axes map MuJoCo camera (right/up/back) to horizontal body-forward/left/up."""
    h,w=depth.shape
    v,u=np.mgrid[0:h:2,0:w:2]
    z=depth[::2,::2].astype(float)
    points=np.stack(((u-(w-1)/2)*z/focal, ((h-1)/2-v)*z/focal, -z),axis=-1)
    x,y,a=(points@optical_axes.T+offset).transpose(2,0,1)
    corridor=(np.isfinite(z)&(z>=.04)&(z<=4)&(abs(y)<=.17))
    obstacle=corridor&(x>=.07)&(x<=.27)&(a>.035)&(a<.50)
    support=corridor&(x>=.07)&(x<=.25)&(abs(a)<=.018)
    lat=np.minimum(3,((y[support]+.17)/.34*4).astype(int))
    fwd=np.minimum(2,((x[support]-.07)/.18*3).astype(int))
    cells=len(np.unique(lat+4*fwd))
    return ('blocked' if obstacle.any() else 'clear' if cells==12 else 'unknown'),cells,obstacle


def render(b):
    r=b.renderer
    r.update_scene(b.d,camera=b.cam,scene_option=b.opt)
    r.enable_depth_rendering()
    try:depth=r.render().copy()
    finally:r.disable_depth_rendering()
    r.enable_segmentation_rendering()
    try:seg=r.render().copy()
    finally:r.disable_segmentation_rendering()
    return depth,seg


def replay(d,out,blocked):
    result=json.loads((d/'result.json').read_text())
    with np.load(d/'trajectory.npz') as tr:q=tr['qpos']
    b=Bench(None,obstacle=blocked)
    ticks=[e for e in result['events'] if e['event']=='corridor_depth']
    rows=[];images=[]
    try:
        bar=b.m.geom('barrier').id if blocked else -1
        robot=np.flatnonzero((b.m.geom_bodyid!=0)&((b.m.geom_contype!=0)|(b.m.geom_conaffinity!=0)))
        def place(tick):
            b.d.qpos[:]=q[tick-1];mj.mj_forward(b.m,b.d)
        def gap():
            return min(mj.mj_geomDistance(b.m,b.d,bar,int(g),2.,None) for g in robot)
        for e in ticks:
            place(e['tick'])
            depth,seg=render(b);images.append(depth)
            axes=b.d.cam_xmat[b.cam].reshape(3,3);cam=b.d.cam_xpos[b.cam]
            body=b.d.body('trunk_base')
            yaw=math.atan2(body.xmat[3],body.xmat[0])
            co,si=math.cos(yaw),math.sin(yaw)
            level=np.array([[co,si,0],[-si,co,0],[0,0,1]])
            off=level@(cam-[body.xpos[0],body.xpos[1],0])
            f=depth.shape[0]/2/math.tan(math.radians(b.m.cam_fovy[b.cam]/2))
            state,cells,obs=footprint(depth,f,level@axes,off)
            pitch=math.asin(float(np.clip(axes[2,2],-1,1)));roll=math.atan2(axes[2,0],axes[2,1])
            legacy=assess((1000*depth[::2,::2]).tolist(),Calibration(f/2,f/2,95.5/2,71.5/2,cam[2],pitch),1,0).state() if abs(roll)<.08 else 'unknown'
            geom=(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))&(seg[:,:,0]>=0)
            hit=geom&(seg[:,:,0]==bar);self_mask=np.zeros(geom.shape,bool)
            self_mask[geom]=b.m.geom_bodyid[seg[:,:,0][geom]]!=0
            rows.append(dict(step=e['step'],tick=e['tick'],rig=e['state'],legacy=legacy,footprint=state,cells=cells,
                             barrier_pixels=int(hit.sum()),blocked_samples=int(obs.sum()),barrier_samples=int((obs&hit[::2,::2]).sum()),
                             self_samples=int((obs&self_mask[::2,::2]).sum()),gap_cm=round(100*gap(),3) if blocked else None))
        brake={}
        if blocked:
            halt=next(e for e in result['events'] if e['event']=='stop')
            gaps=[]
            for tick in range(ticks[-1]['tick'],halt['tick']+1):
                place(tick);gaps.append(gap())
            brake=dict(trigger_gap_cm=round(100*gaps[0],3),minimum_gap_cm=round(100*min(gaps),3),
                       body_peak_cm=halt['peak_cm'])
    finally:b.close()
    name=d.name
    np.savez_compressed(out/(name+'.npz'),depth_m=images,ticks=[r['tick'] for r in rows])
    (out/(name+'.json')).write_text(json.dumps(rows,indent=2))
    return dict(case=name,count=len(rows),legacy=dict(Counter(r['legacy'] for r in rows)),
                footprint=dict(Counter(r['footprint'] for r in rows)),
                first_visible_step=next((r['step'] for r in rows if r['barrier_pixels']),None),
                first_barrier_vote=next((r for r in rows if r['barrier_samples']),None),
                final=rows[-1],brake=brake)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    rows=[replay(a.input/c,a.out,c=='blocked') for c in ('clear','blocked')]
    (a.out/'report.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))

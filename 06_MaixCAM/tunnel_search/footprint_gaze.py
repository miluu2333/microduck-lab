"""Kinematic gaze feasibility on saved poses; not a physically executed head motion."""
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from mount_bench import Bench
from footprint_replay import footprint


def samples(folder):
    with np.load(folder/'trajectory.npz') as tr:
        q=tr['qpos']
    return [(e['step'],q[e['tick']-1]) for e in json.loads((folder/'result.json').read_text())['events']
            if e['event']=='corridor_depth']


def measure(b, pose, neck, head):
    b.d.qpos[:]=pose
    b.d.qpos[b.addr]=np.deg2rad([neck,head,0,0])
    mj.mj_forward(b.m,b.d)
    return live_measure(b)


def live_measure(b):
    """Read the present camera. No joint reset or simulation step here."""
    r=b.renderer
    r.update_scene(b.d,camera=b.cam,scene_option=b.opt)
    r.enable_depth_rendering()
    try:depth=r.render().copy()
    finally:r.disable_depth_rendering()
    trunk=b.d.body('trunk_base')
    yaw=math.atan2(trunk.xmat[3],trunk.xmat[0])
    co,si=math.cos(yaw),math.sin(yaw)
    rot=np.array([[co,si,0],[-si,co,0],[0,0,1]])
    off=rot@(b.d.cam_xpos[b.cam]-[trunk.xpos[0],trunk.xpos[1],0])
    f=depth.shape[0]/2/math.tan(math.radians(b.m.cam_fovy[b.cam]/2))
    state,cells,obs=footprint(depth,f,rot@b.d.cam_xmat[b.cam].reshape(3,3),off)
    return dict(state=state,cells=cells,obstacle_pixels=int(obs.sum()))


def run(root,out):
    out.mkdir(parents=True,exist_ok=False)
    clear=samples(root/'clear');blocked=samples(root/'blocked')
    train={0,5,10,15,20}
    grid=[];rows=[]
    for barrier in (False,True):
        cam=Bench(None,obstacle=barrier)
        try:
            if not barrier:
                for n in (-60,-40,-20,0,20):
                    for h in (15,35,55,75):
                        m=[measure(cam,q,n,h) for i,q in clear if i in train]
                        grid.append(dict(neck=n,head=h,clear=sum(v['state']=='clear' for v in m),
                                         min_cells=min(v['cells'] for v in m),sum_cells=sum(v['cells'] for v in m)))
                best=max(grid,key=lambda v:(v['clear'],v['min_cells'],v['sum_cells'],-abs(v['neck'])-abs(v['head'])))
            for i,q in blocked if barrier else clear:
                rows.append(dict(case='blocked' if barrier else 'clear',step=i,
                                 split='control' if barrier else 'select' if i in train else 'held_out',
                                 **measure(cam,q,best['neck'],best['head'])))
        finally:cam.close()
    result=dict(best=best,grid=grid,rows=rows)
    (out/'report.json').write_text(json.dumps(result,indent=2))
    print(best,[(s,sum(v['state']=='clear' for v in rows if v['split']==s),sum(v['split']==s for v in rows)) for s in ('select','held_out')])
    print([(v['step'],v['state']) for v in rows if v['case']=='blocked'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    run(a.input,a.out)

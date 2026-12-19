"""Mounted lateral range feasibility; exact simulation extrinsics, no layout in estimator."""
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from footprint_gaze import live_measure
from mount_bench import Bench
from physical_body import Body
from scan_strategy import scan_live
from station_check import MODE


def estimate(depth,axes,offset,focal,yaw):
    """Horizontal band around a requested heading, measured from trunk centre."""
    h,w=depth.shape
    v,u=np.mgrid[:h,:w]
    rays=np.stack(((u-(w-1)/2)/focal,((h-1)/2-v)/focal,-np.ones_like(v)),axis=-1)@axes.T
    side=np.array([math.cos(yaw),math.sin(yaw),0])
    along=rays@side
    across=rays@np.array([-side[1],side[0],0])
    band=(along>0)&(abs(across)<along*math.tan(math.radians(5)))&(abs(rays[:,:,2])<along*math.tan(math.radians(3)))
    count=int(band.sum())
    valid=band&np.isfinite(depth)&(depth>=.04)&(depth<=4)
    if count<30 or valid.sum()<.8*count:return None,count
    dist=float(np.quantile((depth*along)[valid],.2)+offset@side)
    return (dist if .02<dist<4 else None),count


def capture(cam,heading,angles=(math.pi/2,-math.pi/2)):
    r=cam.renderer;r.update_scene(cam.d,camera=cam.cam,scene_option=cam.opt);r.enable_depth_rendering()
    try:depth=r.render().copy()
    finally:r.disable_depth_rendering()
    axes=cam.d.cam_xmat[cam.cam].reshape(3,3)
    offset=cam.d.cam_xpos[cam.cam]-cam.d.body('trunk_base').xpos
    f=depth.shape[0]/2/math.tan(math.radians(cam.m.cam_fovy[cam.cam]/2))
    return [estimate(depth,axes,offset,f,heading+a) for a in angles]


def replay(d,out):
    cam=Bench(None)
    frames=json.loads((d/'frames.json').read_text())
    with np.load(d/'trajectory.npz') as tr:q=tr['qpos']
    rows=[]
    try:
        for f in frames:
            if 'left' not in f:continue
            cam.d.qpos[:]=q[f['tick']-1];mj.mj_forward(cam.m,cam.d)
            mat=cam.d.body('trunk_base').xmat;az=math.atan2(mat[3],mat[0])
            sides=capture(cam,az);rows.append(dict(tick=f['tick'],head=sides,ideal=[f['left'],f['right']]))
    finally:cam.close()
    (out/'replay.json').write_text(json.dumps(rows,indent=2))
    return dict(samples=len(rows),left=sum(r['head'][0][0] is not None for r in rows),
                right=sum(r['head'][1][0] is not None for r in rows))


def scan_stopped(d,cam,b,*,front=False,heading=None):
    s=b.sample();az=s['heading'] if heading is None else heading;values={}
    def observe(v,img):
        if v['view'] in ('left','right') and v['reason']=='ready':
            mj.mj_forward(b.m,b.d)
            values[v['view']]=capture(cam,az)[int(v['view']=='right')][0]
        if front and v['view']=='return' and v['reason']=='ready':
            mj.mj_forward(b.m,b.d)
            values['front']=capture(cam,az,(0,))[0][0]
    rows=scan_live(d,cam,b,MODE,s['x'],s['y'],az,[('left',20,20,90),('center',20,20,0),
                      ('right',20,20,-90),('return',20,20,0)],on_view=observe)
    pair=[values.get(k) for k in ('left','right')]
    result=dict(valid=len(rows)==4 and all(v['reason']=='ready' for v in rows) and None not in pair,ranges=pair)
    if front:
        result['front']=values.get('front')
        result['valid']=result['valid'] and result['front'] is not None
    return result


def scan(d,x,y):
    d.mkdir();cam=Bench(None);b=Body(cam.m);cam.d=b.d
    try:
        b.d.qpos[:2]=[x,y];mj.mj_forward(b.m,b.d)
        readings=[]
        def observe(v,img):
            mj.mj_forward(b.m,b.d)
            s=b.sample();head=capture(cam,0.)
            if v['view'] in ('left','right'):
                left=v['view']=='left';value,n=head[0 if left else 1]
                # Offline scoring: distance to the inner face of this fixture's side wall.
                truth=((1.648 if x>1 else .358)-s['y']) if left else (s['y']+(1.448 if x>1 else .358))
                readings.append(dict(side=v['view'],ready=v['reason']=='ready',m=value,pixels=n,
                                     truth_m=truth,error_cm=None if value is None else 100*(value-truth)))
        views=scan_live(d,cam,b,MODE,x,y,0.,[('left',20,20,90),('center',20,20,0),
                                              ('right',20,20,-90),('return',20,20,0)],on_view=observe)
        # Reacquire downward view in a separate call to avoid enforcing lateral yaw readiness on down.
        s=b.sample()
        if views[-1]['view']=='return' and views[-1]['reason']=='ready':
            sub=d/'down';sub.mkdir()
            down=scan_live(sub,cam,b,MODE,s['x'],s['y'],s['heading'],[('down',20,75,0)])
            mj.mj_forward(b.m,b.d);floor=live_measure(cam) if down[-1]['reason']=='ready' else None
        else:floor=None
        poses=np.array(b.poses);drift=float(np.linalg.norm(poses[:,:2]-[x,y],axis=1).max())
        np.savez_compressed(d/'trajectory.npz',qpos=poses,time=[r['t'] for r in b.log])
        passed=bool(len(readings)==2 and all(r['ready'] and r['m'] is not None and abs(r['error_cm'])<=5 for r in readings)
                    and floor and floor['state']=='clear' and drift<=.08 and all(s['kind']=='pose' for s in b.log))
        return dict(case=d.name,readings=readings,floor=floor,max_cm=round(100*drift,3),
                    seconds=round(b.d.time,2),passed=passed)
    finally:cam.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    result=dict(replay=replay(a.input,a.out),scans=[scan(a.out/name,x,y) for name,x,y in
                [('straight',.4,0),('offset',.4,.08),('junction',1.2,0)]])
    text=json.dumps(result,indent=2);(a.out/'report.json').write_text(text);print(text)
    raise SystemExit(0 if all(r['passed'] for r in result['scans']) else 2)

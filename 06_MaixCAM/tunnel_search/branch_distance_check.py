"""Verify physical displacement, fresh floor evidence and obstacle clearance."""
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from footprint_gaze import live_measure
from footprint_replay import footprint,render
from mount_bench import Bench
from opening_check import load,window


def audit(d,blocked):
    log=load(d/'result.json');ev=load(d/'branch/events.json')
    with np.load(d/'trajectory.npz') as tr:q,t,mode=tr['qpos'],tr['time'],tr['mode']
    start=next(e['tick'] for e in log['events'] if e['event']=='J1')
    walk=np.flatnonzero(mode[start:]=='walk')+start
    states={e['tick']:e for e in ev if e['event']=='floor'}
    checks=dict(clock=log['same_data'] and np.allclose(t,np.arange(1,len(q)+1)*.02,rtol=0,atol=1e-8),
                stations=all(window(d,tag,t,q[:,:2])['ok'] for tag in ('S','J1')),choice=ev[0]['side']=='right')
    if not len(walk):return dict(passed=False,status=log['reason'],walk_ticks=0)
    i,j=int(walk[0]),int(walk[-1]+1)
    fwd=float(100*(q[i-1,1]-q[j-1,1]))
    cross=float(100*abs(q[i-1:j,0]-q[i-1,0]).max())
    peak=float(100*np.linalg.norm(q[j-1:,:2]-q[j-1,:2],axis=1).max())
    halt=next(e for e in reversed(ev) if e['event']=='halt')
    checks['brake']=peak<=8 and abs(peak-halt['peak_cm'])<.006 and halt['result']=='held' and all(mode[j:]=='pose')
    cam=Bench(None,branch_barrier=blocked);hits=0;gap=None
    def place(tick):
        cam.d.qpos[:]=q[tick-1];mj.mj_forward(cam.m,cam.d)
    try:
        replay=[]
        for k in walk:
            place(k);v=live_measure(cam)
            replay.append(v['state']==states[k]['state']=='clear' and v['cells']==states[k]['cells']==12)
        checks['frames']=all(replay)
        if blocked:
            place(j);depth,seg=render(cam);trunk=cam.d.body('trunk_base')
            az=math.atan2(trunk.xmat[3],trunk.xmat[0]);c,s=math.cos(az),math.sin(az)
            rot=np.array([[c,s,0],[-s,c,0],[0,0,1]])
            off=rot@(cam.d.cam_xpos[cam.cam]-[*trunk.xpos[:2],0]);f=72/math.tan(math.radians(cam.m.cam_fovy[cam.cam]/2))
            st,_,mask=footprint(depth,f,rot@cam.d.cam_xmat[cam.cam].reshape(3,3),off)
            bar=cam.m.geom('branch_barrier').id
            hits=int((mask&(seg[::2,::2,0]==bar)&(seg[::2,::2,1]==int(mj.mjtObj.mjOBJ_GEOM))).sum())
            geom=np.flatnonzero((cam.m.geom_bodyid!=0)&((cam.m.geom_contype!=0)|(cam.m.geom_conaffinity!=0)))
            gaps=[]
            for k in range(i,len(q)+1):
                place(k);gaps.append(min(mj.mj_geomDistance(cam.m,cam.d,bar,int(g),2.,None) for g in geom))
            gap=round(100*min(gaps),3)
            checks['outcome']=log['reason']=='floor_blocked' and st=='blocked' and hits>0 and gap>0
        else:checks['outcome']=log['reason']=='branch_probe_complete' and fwd>=25
        checks['cross']=cross<=10
    finally:cam.close()
    return dict(case=d.name,status=log['reason'],passed=bool(all(checks.values())),walk_ticks=len(walk),forward_cm=round(fwd,3),
                cross_cm=round(cross,3),brake_cm=round(peak,3),barrier_hits=hits,min_gap_cm=gap,checks={k:bool(v) for k,v in checks.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    rows=[audit(a.root/c,c=='barrier') for c in ('clear','barrier')]
    text=json.dumps(rows,indent=2);(a.root/'audit.json').write_text(text);print(text)
    raise SystemExit(0 if all(r['passed'] for r in rows) else 2)

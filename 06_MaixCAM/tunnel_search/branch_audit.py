"""Verify J1 turn outcomes from saved trajectories and mounted images."""
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from footprint_gaze import live_measure
from mount_bench import Bench
from opening_check import load,window


def audit(d):
    log=load(d/'result.json');ev=load(d/'branch/events.json')
    with np.load(d/'trajectory.npz') as tr:q,t,mode=tr['qpos'],tr['time'],tr['mode']
    first=ev[0];j=next(e for e in log['events'] if e['event']=='J1')
    start=j['tick'];walk=np.flatnonzero(mode[start:]=='walk')+start
    windows={k:window(d,k,t,q[:,:2]) for k in ('S','J1')}
    checks=dict(clock=log['same_data'] and np.allclose(t,np.arange(1,len(q)+1)*.02,atol=1e-8,rtol=0),
                station=all(v['ok'] for v in windows.values()) and start==first['start'] and start<first['tick'])
    frames={e['tick']:e for e in ev if e['event']=='floor'}
    cam=Bench(None)
    try:
        replay=[]
        for k in walk:
            cam.d.qpos[:]=q[k-1];mj.mj_forward(cam.m,cam.d);v=live_measure(cam)
            replay.append(v['state']==frames[k]['state']=='clear' and v['cells']==frames[k]['cells']==12)
    finally:cam.close()
    checks['fresh_frames']=all(replay)
    qw,qx,qy,qz=q[:,3:7].T
    heading=np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
    turned=next((e for e in ev if e['event']=='turned'),None)
    actual=round(math.degrees(heading[turned['tick']-1]),2) if turned else None
    forward=None
    if d.name=='clear':
        forward=round(float(-100*(q[walk[-1],1]-q[walk[0]-1,1])),3) if len(walk) else None
        checks['decision']=(log['reason']=='branch_probe_complete' and first['side']=='right' and len(walk)==12
                            and actual is not None and abs(actual+90)<5 and forward is not None and forward>0)
        checks['brakes']=all(e['result']=='held' and e['peak_cm']<=8 for e in ev if e['event']=='halt')
    elif d.name=='unknown_side':
        checks['decision']=log['reason']=='no_branch_evidence' and None in first['ranges'] and not turned and len(walk)==0
    elif d.name=='floor_dropout':
        checks['decision']=bool(turned) and log['reason']=='floor_unknown' and len(walk)==0 and any(e['state']=='unknown' for e in frames.values())
    return dict(case=d.name,passed=bool(all(checks.values())),status=log['reason'],side=first['side'],
                ranges=first['ranges'],turn_heading_deg=actual,walk_ticks=len(walk),forward_cm=forward,
                checks={k:bool(v) for k,v in checks.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    rows=[audit(a.root/k) for k in ('clear','unknown_side','floor_dropout')]
    text=json.dumps(rows,indent=2);(a.root/'audit.json').write_text(text);print(text)
    raise SystemExit(0 if all(r['passed'] for r in rows) else 2)

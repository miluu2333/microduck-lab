"""Verify short simulated walks with downward gaze; truth used only for scoring."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from footprint_walk import trial


def audit(folder, reason):
    log=json.loads((folder/'result.json').read_text())
    with np.load(folder/'trajectory.npz') as tr:
        q,t,mode=tr['qpos'],tr['time'],tr['mode']
    frames=log['checks']
    ticks=np.flatnonzero(mode=='walk')
    stop=frames[-1]['tick']
    peak=100*np.linalg.norm(q[stop-1:,:2]-q[stop-1,:2],axis=1).max()
    qw,qx,qy,qz=q[stop-1,3:7]
    yaw=math.degrees(math.atan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz)))
    guards=bool(np.array_equal([f['tick'] for f in frames[:-1]],ticks)
                and all(f['state']=='clear' and f['cells']==12 for f in frames[:-1])
                and len(ticks)==log['walk_ticks'] and np.all(mode[stop:]=='pose')
                and np.allclose(t,np.arange(1,len(q)+1)*.02,atol=1e-8,rtol=0))
    expected=(len(ticks)==log['horizon'] and frames[-1]['state']=='clear') if reason=='walk_horizon' else (
        frames[-1]['state']==reason and (reason!='unknown' or len(ticks)==4))
    ok=bool(guards and expected and reason==log['reason'] and log['halt']['result']=='held'
            and peak<=8 and abs(peak-log['halt']['peak_cm'])<.006 and log['min_up']>=.90)
    return dict(case=folder.name,passed=ok,reason=log['reason'],guards=guards,walk=len(ticks),
                before_brake_x_cm=round(float(100*q[stop-1,0]),2), yaw_deg=round(yaw,2),
                brake_peak_cm=round(float(peak),3),halt=log['halt']['result'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path);p.add_argument('--speed',type=float,default=.12)
    p.add_argument('--audit-only',action='store_true');a=p.parse_args()
    rows=[]
    for name,h,reason in [(f'phase{h}',h,'walk_horizon') for h in (146,150,154,158)]+[
                          ('barrier',158,'blocked'),('dropout',158,'unknown')]:
        dest=a.out/name
        if not a.audit_only:trial(dest,barrier=name=='barrier',dropout=name=='dropout',
                                  feedback=True,horizon=h,speed=a.speed)
        rows.append(audit(dest,reason))
    (a.out/'audit.json').write_text(json.dumps(rows,indent=2))
    print(rows);raise SystemExit(0 if all(r['passed'] for r in rows) else 2)

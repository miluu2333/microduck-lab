"""Score the paired second branch segments. World coordinates are for audit only."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from footprint_gaze import live_measure
from mount_bench import Bench
from opening_check import load,window


def audit(d):
    log=load(d/'result.json');ev=load(d/'branch/events.json')
    with np.load(d/'trajectory.npz') as tr:
        q,t,mode=tr['qpos'],tr['time'],tr['mode']
    scan=next(e for e in ev if e['event']=='mid_scan');s=scan['tick']
    walk=np.flatnonzero(mode[s:]=='walk')+s
    checks=dict(clock=log['same_data'] and np.allclose(t,np.arange(1,len(q)+1)*.02,rtol=0,atol=1e-8),
                stations=all(window(d,k,t,q[:,:2])['ok'] for k in ('S','J1')))
    row=dict(case=d.name,status=log['reason'],walk_ticks=len(walk),ranges=scan['ranges'],front=scan['front'])
    if d.name=='dropout':
        checks['refused']=not scan['valid'] and scan['front'] is None and len(walk)==0 and log['reason']=='mid_scan_unknown'
    else:
        i,j=int(walk[0]),int(walk[-1]+1);xy=q[:,:2];floor={e['tick']:e for e in ev if e['event']=='mid_floor'}
        cam=Bench(None)
        try:
            replay=[]
            for tick in walk:
                cam.d.qpos[:]=q[tick-1];mj.mj_forward(cam.m,cam.d);v=live_measure(cam)
                replay.append(v['cells']==floor[tick]['cells']==12 and v['state']==floor[tick]['state']=='clear')
        finally:cam.close()
        peak=float(100*np.linalg.norm(xy[j-1:]-xy[j-1],axis=1).max())
        halt=next(e for e in reversed(ev) if e['event']=='halt')
        checks.update(floor=all(replay) and all(floor[k]['state']=='clear' for k in range(i-2,i+1)),
                      brake=peak<=8 and abs(peak-halt['peak_cm'])<.006 and halt['result']=='held',
                      motion=len(walk)==80 and log['reason']=='mid_segment_complete' and np.all(mode[j:]=='pose'))
        # Both branch sidewalls are centred about world x=1.2 m.
        center=lambda k:round(float(100*abs(xy[k,0]-1.2)),3)
        row.update(advance_cm=round(float(100*(xy[i-1,1]-xy[j-1,1])),3),brake_cm=round(peak,3),
                   scan_offset_cm=center(s-1),start_offset_cm=center(i-1),prebrake_offset_cm=center(j-1),held_offset_cm=center(-1))
    return dict(**row,checks={k:bool(v) for k,v in checks.items()},passed=bool(all(checks.values())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    rows=[audit(a.root/k) for k in ('steer','straight','dropout')]
    text=json.dumps(rows,indent=2);(a.root/'audit.json').write_text(text);print(text)
    raise SystemExit(0 if all(r['passed'] for r in rows) else 2)

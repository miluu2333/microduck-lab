"""Verify the first home cruise burst from saved poses (not a whole-route score)."""
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from footprint_gaze import live_measure
from mount_bench import Bench


def replay(root,case):
    p=root/case
    events=json.loads((p/'branch/events.json').read_text())
    with np.load(p/'trajectory.npz') as tr:
        mode,q=tr['mode'],tr['qpos']
    begin=next(i for i,e in enumerate(events) if e['event']=='home_return_cruise_begin' and e['number']==0)
    end=next(i for i in range(begin+1,len(events)) if events[i]['event']=='home_return_cruise_end')
    segment=events[begin:end+1]
    start,stop=segment[0]['tick'],segment[-1]['tick']
    plan=next(e for e in segment if e['event']=='home_return_mid_plan')
    floors={e['tick']:e['state'] for e in segment if e['event']=='home_return_mid_floor'}
    walk=set((np.flatnonzero(mode[start:stop]=='walk')+start+1).tolist())
    check=sorted({w-i for w in walk for i in ((1,) if w-1 in walk else (1,2,3))})
    errors=[]
    cam=Bench(None if case=='absent' else case)
    try:
        for t in check:
            cam.d.qpos[:]=q[t-1]
            mj.mj_forward(cam.m,cam.d)
            measured=live_measure(cam)['state']
            if floors.get(t)!='clear' or measured!='clear':
                errors.append([t,floors.get(t),measured])
    finally:cam.close()
    status=segment[-1]['status']
    return dict(passed=status=='mid_segment_complete' and len(walk)==plan['horizon']>0 and not errors,
                status=status,walk=len(walk),horizon=plan['horizon'],frames=len(check),
                bias_degrees=float(np.rad2deg(plan['bias'])),errors=errors)


if __name__=='__main__':
    root=Path(sys.argv[1])
    report={case:replay(root,case) for case in ('A','B','absent')}
    (root/'first_home_replay.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
    sys.exit(0 if all(r['passed'] for r in report.values()) else 2)

"""Replay only compensated A-to-J1 segments, not the entire mission."""
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from footprint_gaze import live_measure
from mount_bench import Bench


def audit(base,fixture):
    root=base/fixture
    events=json.loads((root/'branch/events.json').read_text())
    with np.load(root/'trajectory.npz') as tr:
        q,mode=tr['qpos'],tr['mode']
    prefix='junction1_return_'
    floors={e['tick']:e['state'] for e in events if e['event']==prefix+'mid_floor'}
    rows=[]
    cam=None
    try:
        for i,event in enumerate(events):
            if event['event']!=prefix+'pulse_compensation':continue
            start=event['tick']
            end=next(e['tick'] for e in events[i+1:] if e['event']==prefix+'cruise_end')
            walk=set((np.flatnonzero(mode[start:end]=='walk')+start+1).tolist())
            checks=sorted({w-k for w in walk for k in ((1,) if w-1 in walk else (1,2,3))})
            errors=[]
            if checks and cam is None:cam=Bench(None if fixture=='absent' else fixture)
            for t in checks:
                cam.d.qpos[:]=q[t-1]
                mj.mj_forward(cam.m,cam.d)
                state=live_measure(cam)['state']
                if state!='clear' or floors.get(t)!='clear':
                    errors.append([t,state,floors.get(t)])
            rows.append(dict(start=start,end=end,cap=event['cap'],walk=len(walk),
                             frames=len(checks),mismatches=errors))
    finally:
        if cam is not None:cam.close()
    return rows


if __name__=='__main__':
    base=Path(sys.argv[1])
    rows={case:audit(base,case) for case in ('A','absent','B')}
    (base/'pulse_floor_replay.json').write_text(json.dumps(rows,indent=2)+'\n')
    print({case:[len(rr),sum(r['frames'] for r in rr)] for case,rr in rows.items()})
    sys.exit(0 if all(not r['mismatches'] and r['walk']<=r['cap'] for rr in rows.values() for r in rr) else 2)

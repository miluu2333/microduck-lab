"""Replay the continuous J1 departure and cruise, and verify S from saved images."""
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from footprint_gaze import live_measure
from mount_bench import Bench
from return_j1_audit import arrival_window, verify


def audit(folder,case):
    prior=verify(folder)
    events=json.loads((folder/'branch/events.json').read_text())
    with np.load(folder/'trajectory.npz') as tr:
        q,mode=tr['qpos'],tr['mode']
    first=next(e['tick'] for e in events if e['event']=='home_return_begin')
    arrived=next(e for e in events if e['event']=='return_junction')
    land=folder/'branch/B/home_route/S'
    station=arrival_window(land,q,mode,'S',[0.,0.])
    log=json.loads((land/'adjust.json').read_text()) if (land/'adjust.json').exists() else []
    last=round(log[0]['t']/.02) if log else len(mode)
    walk=(np.flatnonzero(mode[first:last]=='walk')+first+1).tolist()
    ticks=set(walk)
    needed=sorted({w-i for w in walk for i in ((1,) if w-1 in ticks else (1,2,3))})
    floor={e['tick']:e['state'] for e in events if e['event'] in ('home_return_floor','home_return_mid_floor')}
    mismatch=[]
    cam=Bench('B')
    try:
        for t in needed:
            cam.d.qpos[:]=q[t-1];mj.mj_forward(cam.m,cam.d)
            if floor.get(t)!='clear' or live_measure(cam)['state']!='clear':mismatch.append(t)
    finally:cam.close()
    starts=[e['tick'] for e in events if e['event']=='home_return_cruise_begin']
    final_attempt=int(np.count_nonzero(mode[(starts[-1] if starts else first):]=='walk'))
    reason=prior['reason']
    expected={'clear':'B_return_S_confirmed','hidden':'B_return_S_missing','dropout':'B_return_floor_unknown'}
    upstream=(prior['continuous_departure'] and prior['confirmed'] and not prior['floor_mismatches']
              and arrived['status']=='visual_arrival' and arrived['tick']==first)
    passed=(upstream and mode[-1]=='pose' and reason==expected[case] and not mismatch
            and (station['confirmed'] and len(walk)>0 if case=='clear' else
                 not station['confirmed'] and final_attempt==0 and (case!='dropout' or not walk)))
    return dict(passed=bool(passed),reason=reason,upstream_verified=upstream,station=station,
                departure_cruise_walk_ticks=len(walk),checked_floor_frames=len(needed),
                floor_mismatches=mismatch,final_attempt_walks=final_attempt,
                final_distance_S_cm=float(100*np.linalg.norm(q[-1,:2])))


if __name__=='__main__':
    root=Path(sys.argv[1])
    rows={c:audit(root/c,c) for c in ('clear','hidden','dropout')}
    (root/'home_audit.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows,indent=2))
    sys.exit(0 if all(row['passed'] for row in rows.values()) else 2)

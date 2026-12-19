"""Re-render the depth and score B departure using the saved continuous path."""
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from footprint_gaze import live_measure
from mount_bench import Bench


def verify(folder,dropout):
    log=json.loads((folder/'branch/events.json').read_text())
    reason=json.loads((folder/'result.json').read_text())['reason']
    begin=next(e for e in log if e['event']=='return_begin')
    stop=next((e for e in log if e['event']=='return_stop'),None)
    turn=next(e for e in log if e['event']=='return_turn_stop')
    walks=[e['tick'] for e in log if e['event']=='return_walk']
    floor={e['tick']:e['state'] for e in log if e['event']=='return_floor'}
    with np.load(folder/'trajectory.npz') as tr:
        q=tr['qpos']
        walk_mode=tr['mode'][begin['tick']:]=='walk'
    clean=walks==[begin['tick']+int(i)+1 for i in np.flatnonzero(walk_mode)]
    direction=np.array([math.cos(begin['desired']),math.sin(begin['desired'])])
    start=(walks[0]-2) if walks else turn['tick']-1
    progress=float(100*(q[-1,:2]-q[start,:2])@direction)
    replay=[]
    if walks:
        needed=sorted(set([walks[0]-3,walks[0]-2]+[tick-1 for tick in walks]))
        cam=Bench('B')
        try:
            for tick in needed:
                cam.d.qpos[:]=q[tick-1]
                mj.mj_forward(cam.m,cam.d)
                hit=live_measure(cam)
                replay.append((tick,hit['state'],floor.get(tick)))
        finally:
            cam.close()
    floor_verified=bool(replay and all(live==logged=='clear' for _,live,logged in replay))
    expected='B_return_floor_unknown' if dropout else 'B_return_probe_complete'
    passed=bool(reason==expected and clean and stop and stop['result']=='held' and turn['result']=='held'
                and (not walks and 'unknown' in floor.values() if dropout
                     else len(walks)==32 and floor_verified and progress>0))
    return dict(passed=passed,reason=reason,walk_ticks=len(walks),advance_cm=progress,
                floor_verified=floor_verified,floor_replayed=len(replay),turn_result=turn['result'],
                stop_result=stop['result'] if stop else None,returned_to_J1=False,returned_to_S=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args()
    report={k:verify(a.folder/k,k=='dropout') for k in ('clear','dropout')}
    text=json.dumps(report,indent=2)+'\n';(a.folder/'audit.json').write_text(text);print(text)
    raise SystemExit(0 if all(row['passed'] for row in report.values()) else 2)

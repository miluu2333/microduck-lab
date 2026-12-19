"""Score the continuous B endpoint trials using ground truth only after the run."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from station_odometry import level, rotation


def audit(folder):
    log=json.loads((folder/'branch/B/adjust.json').read_text())
    reason=json.loads((folder/'result.json').read_text())['reason']
    with np.load(folder/'trajectory.npz') as tr:
        q=tr['qpos']
        mode=tr['mode']
    target=np.array([1.2,-1.1])
    decisions=[]
    image=None
    for e in log:
        if e['event']=='observation':
            image=np.array([e['forward'],e['left']])
        if e['event']=='odometry':
            pose=q[round(e['t']/.02)-1]
            R=rotation(pose[3:7])
            truth=level(math.atan2(R[1,0],R[0,0])).T@(target-pose[:2])
            live=np.array([e['forward'],e['left']])
            decisions.append(dict(t=e['t'],ticks=e['ticks'],truth_cm=100*np.linalg.norm(truth),
                stale_error_cm=100*np.linalg.norm(truth-image),live_error_cm=100*np.linalg.norm(truth-live)))
    windows=[]
    for e in log:
        if e['event']=='window_pass':
            lo,hi=(round(e[k]/.02)-1 for k in ('begin','t'))
            windows.append(dict(seconds=e['t']-e['begin'],samples=e['samples'],
                max_true_cm=100*np.linalg.norm(q[lo:hi+1,:2]-target,axis=1).max()))
    first=next(e['tick'] for e in log if e['event']=='view_sample')
    return dict(reason=reason,decisions=decisions,windows=windows,
                pulses=[e['count'] for e in log if e['event']=='pulse'],
                walk_after_first_view=int(sum(mode[first:]=='walk')),
                end_cm=100*np.linalg.norm(q[-1,:2]-target))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path)
    p.add_argument('--cases',nargs='+',default=('clear','hidden'))
    a=p.parse_args();root=a.folder
    result={name:audit(root/name) for name in a.cases}
    text=json.dumps(result,indent=2,allow_nan=False)
    (root/'audit.json').write_text(text);print(text)

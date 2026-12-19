"""Recheck red target observations from saved RGB and the continuous trajectory."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from endpoint_target import frame_result, verdict


def audit(folder,expected):
    d=folder/'branch/B'
    state=json.loads((d/'target/target.json').read_text())
    log=json.loads((d/'adjust.json').read_text())
    arrived=next(e for e in log if e['event']=='window_pass')
    begin=round(arrived['t']/.02)
    samples=state['samples']
    frames=[]
    for s in samples:
        image=cv2.imdecode(np.fromfile(d/'target'/f"{s['view']}.png",dtype=np.uint8),cv2.IMREAD_COLOR)
        frames.append(frame_result(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))
    with np.load(folder/'trajectory.npz') as tr:
        pose_only=bool(np.all(tr['mode'][begin-1:]=='pose'))
        xy=tr['qpos'][begin-1:,:2]
        max_drift_cm=float(100*np.linalg.norm(xy-xy[0],axis=1).max())
    ticks=[e['tick'] for e in samples]
    distinct=bool(len(ticks)==2 and begin<ticks[0]<ticks[1])
    reason=json.loads((folder/'result.json').read_text())['reason']
    passed=(pose_only and max_drift_cm<=8 and distinct and reason=='B_'+expected
            and state['result']==verdict(frames)==expected and frames==[e['result'] for e in samples])
    return dict(passed=bool(passed),reason=reason,frames=frames,ticks=ticks,arrived_tick=begin,
                pose_only=pose_only,max_drift_cm=max_drift_cm)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args()
    report={k:audit(a.folder/k,v) for k,v in (('present','target_found'),('absent','target_not_seen_here'))}
    text=json.dumps(report,indent=2)+'\n';(a.folder/'audit.json').write_text(text);print(text)
    raise SystemExit(0 if all(row['passed'] for row in report.values()) else 2)

"""Re-render the mounted depth evidence, re-decode station PNGs and audit timing."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from footprint_gaze import live_measure
from footprint_leg import run
from mount_bench import Bench
from opening_check import load,window


def audit(d,case):
    log=load(d/'result.json');frames=load(d/'frames.json');events={e['event']:e for e in log['events']}
    with np.load(d/'trajectory.npz') as tr:
        q,t,mode=tr['qpos'],tr['time'],tr['mode']
    first=events['down_ready']['tick'];end=events['request_stop']['tick'];halt=events['halt']
    xy=q[:,:2];h=halt['tick'];truth=[]
    cam=Bench(None,obstacle=case=='barrier')
    try:
        if case=='hidden':
            for i in range(cam.m.ngeom):
                n=cam.m.geom(i).name or ''
                if n=='plateJ1' or n.startswith('tag1_'):cam.m.geom_group[i]=5
        for f in frames:
            cam.d.qpos[:]=q[f['tick']-1];mj.mj_forward(cam.m,cam.d);truth.append(live_measure(cam))
    finally:cam.close()
    replay=all(all(f[k]==v[k] for k in ('state','cells','obstacle_pixels')) for f,v in zip(frames,truth)
               if not(case=='dropout' and f['tick']==end))
    expected={'clear':'visual_arrival','barrier':'blocked','dropout':'unknown','hidden':'adjust_marker_missing'}
    checks=dict(clock=bool(log['same_data'] and np.allclose(t,np.arange(1,len(q)+1)*.02,rtol=0,atol=1e-8)),
                corridor=([f['tick'] for f in frames]==list(range(first,end+1)) and all(f['state']=='clear' and f['cells']==12 for f in frames[:-1])
                          and np.all(mode[first:end]=='walk') and end-first==events['request_stop']['walks']),
                replay=replay,outcome=log['reason']==expected[case])
    peak=float(100*np.linalg.norm(xy[end-1:h]-xy[end-1],axis=1).max())
    checks['brake']=bool(halt['result']=='held' and peak<=8 and abs(peak-halt['peak_cm'])<.006 and np.all(mode[end:h]=='pose'))
    windows={'S':window(d,'S',t,xy)}
    if case=='clear':windows['J1']=window(d,'J1',t,xy)
    if case in ('clear','hidden'):
        samples=[f for f in frames if 'left' in f];pairs=[b['tick'] for a,b in zip(samples,samples[1:])
                 if b['tick']-a['tick']==4 and min(a['left'],a['right'],b['left'],b['right'])>.9]
        checks['opening']=bool(pairs and pairs[0]==end and events['request_stop']['reason']=='opening' and 'J1' in events)
    else:
        checks['stop_only']=bool('J1' not in events and not(d/'J1').exists() and np.all(mode[end:]=='pose')
                                 and frames[-1]['state']==expected[case])
    if case=='dropout':checks['injection']=bool(end-first==4 and truth[-1]['state']=='clear')
    if case=='hidden':
        views=load(d/'J1/look0/views.json')
        checks['no_id']=bool(any(v['view'].startswith('up') and v['reason']=='ready' for v in views)
                             and all(v['sign'] is None for v in views) and np.all(mode[end:]=='pose'))
    return dict(case=case,passed=bool(all(checks.values()) and all(w['ok'] for w in windows.values())),
                status=log['reason'],walk_ticks=end-first,seconds=round(t[-1],2),brake_cm=round(peak,3),windows=windows,
                checks={k:bool(v) for k,v in checks.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--audit-only',action='store_true');a=p.parse_args()
    rows=[]
    for case in ('clear','barrier','dropout','hidden'):
        d=a.out/case
        if not a.audit_only:run(d,case)
        rows.append(audit(d,case))
    text=json.dumps(rows,indent=2);(a.out/'acceptance.json').write_text(text);print(text)
    raise SystemExit(0 if all(row['passed'] for row in rows) else 2)

"""Audit the fixed S->J1 experiment with mounted lateral scans and floor rechecks."""
import argparse
import json
from pathlib import Path

import numpy as np

from opening_check import load,window


def audit(d):
    log=load(d/'result.json');ev=log['events'];frames=load(d/'frames.json');case=log['case']
    with np.load(d/'trajectory.npz') as tr:
        q,t,mode=tr['qpos'],tr['time'],tr['mode']
    get=lambda name:[e for e in ev if e['event']==name]
    request,=get('request_stop');halt,=get('halt');start=get('down_ready')[0]['tick'];end=request['tick']
    walks=np.flatnonzero(mode[start:end]=='walk')+start
    by_tick={f['tick']:f for f in frames}
    checks=dict(clock=log['same_data'] and np.allclose(t,.02*np.arange(1,len(q)+1),rtol=0,atol=1e-8),
                floor=len(walks)==request['walks'] and all(by_tick[k]['state']=='clear' and by_tick[k]['cells']==12 for k in walks))
    stops=get('scan_halt');scans=get('side_scan');checks['side']=len(stops)==len(scans) and all(s['valid'] for s in scans)
    peaks=[]
    for stop,k in [(s,s['start']) for s in stops]+[(halt,end)]:
        peak=float(100*np.linalg.norm(q[k-1:stop['tick'],:2]-q[k-1,:2],axis=1).max())
        peaks.append(peak)
        checks['brakes']=checks.get('brakes',True) and stop['result']=='held' and abs(peak-stop['peak_cm'])<.006 and peak<=8 and all(mode[k:stop['tick']]=='pose')
    resumes=0
    for stop,scan in zip(stops,scans):
        assert all(mode[stop['tick']:scan['tick']]=='pose')
        future=walks[walks>=scan['tick']]
        if len(future):
            tick=int(future[0]);probes=[e for e in get('floor_recheck') if scan['tick']<=e['tick']<=tick][-3:]
            checks['restarts']=checks.get('restarts',True) and [e['tick'] for e in probes]==list(range(tick-2,tick+1)) and all(e['cells']==12 and e['state']=='clear' for e in probes)
            resumes+=1
    windows={'S':window(d,'S',t,q[:,:2])}
    if case=='clear':windows['J1']=window(d,'J1',t,q[:,:2])
    expected={'clear':'visual_arrival','hidden':'adjust_marker_missing','dropout':'unknown','barrier':'blocked'}
    checks['decision']=log['reason']==expected[case]
    if case in ('clear','hidden'):
        checks['opening']=bool(scans and min(scans[-1]['ranges'])>.9 and all(min(s['ranges'])<=.9 for s in scans[:-1]))
    if case!='clear':checks['no_walk_after_stop']=all(mode[end:]=='pose')
    if case in ('dropout','barrier'):checks['no_station']=not (d/'J1').exists() and by_tick[end]['state']==expected[case]
    return dict(case=case,passed=bool(all(checks.values()) and all(v['ok'] for v in windows.values())),
                status=log['reason'],walk_ticks=len(walks),seconds=round(t[-1],2),scans=len(scans),restarts=resumes,
                brake_max_cm=round(max(peaks),3),final_brake_cm=round(peaks[-1],3),
                windows=windows,checks={k:bool(v) for k,v in checks.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    rows=[audit(a.root/k) for k in ('clear','barrier','dropout','hidden')]
    text=json.dumps(rows,indent=2);(a.root/'acceptance.json').write_text(text);print(text)
    raise SystemExit(0 if all(r['passed'] for r in rows) else 2)

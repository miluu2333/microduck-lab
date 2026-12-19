"""Re-check continuous B → J1 return evidence without running the controller."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from footprint_gaze import live_measure
from mount_bench import Bench, mounted_tag


def ordered_departure(events):
    """Require one causal chain before the *first* return cruise."""
    phases=[('endpoint',{'code':'B','status':'visual_arrival'}),
            ('target',{'code':'B','status':'target_found'}),
            ('return_begin',{}),('return_turn_stop',{'result':'held'}),
            ('return_stop',{'result':'held'}),('return_cruise_begin',{'number':0})]
    ticks=[]
    for event in events:
        name,fields=phases[len(ticks)]
        if event['event']==name and all(event.get(k)==v for k,v in fields.items()):
            ticks.append(event['tick'])
            if len(ticks)==len(phases):
                return ticks==sorted(ticks)
        elif event['event'] in {n for n,_ in phases}:
            return False
    return False


def verify(folder):
    branch=folder/'branch'
    events=json.loads((branch/'events.json').read_text())
    result=json.loads((folder/'result.json').read_text())
    reason=result['reason']
    first=next(e['tick'] for e in events if e['event']=='return_cruise_begin')
    cruises=[e for e in events if e['event']=='return_cruise_end']
    floor={e['tick']:e['state'] for e in events if e['event']=='return_mid_floor'}
    route=branch/'B/return_route/J1'
    with np.load(folder/'trajectory.npz') as tr:
        q=tr['qpos'];mode=tr['mode']
    cruise_end=cruises[-1]['tick'] if cruises else first
    walk_ticks=(np.flatnonzero(mode[first:cruise_end]=='walk')+first+1).tolist()
    needed=sorted(set([k-1 for k in walk_ticks]+[k-3 for k in walk_ticks if k-1 not in walk_ticks]
                      +[k-2 for k in walk_ticks if k-1 not in walk_ticks]))
    mismatched=[]
    if needed:
        cam=Bench('B')
        try:
            for k in needed:
                cam.d.qpos[:]=q[k-1]
                mj.mj_forward(cam.m,cam.d)
                state=live_measure(cam)['state']
                if state!='clear' or floor.get(k)!='clear':mismatched.append([k,state,floor.get(k)])
        finally:
            cam.close()
    row=dict(reason=reason,segments=cruises,walk_ticks=len(walk_ticks),floor_frames=len(needed),
             floor_mismatches=mismatched,confirmed=False,
             continuous_departure=result.get('same_data') is True and ordered_departure(events),
             terminal_pose=bool(mode[-1]=='pose'),
             final_xy_m=q[-1,:2].tolist())
    if cruises:
        begin=max(e['tick'] for e in events if e['event']=='return_cruise_begin')
        row['final_attempt_walk_ticks']=int(np.count_nonzero(mode[begin:]=='walk'))
    row.update(arrival_window(route,q,mode,'J1',[1.2,0.]))
    return row


def arrival_window(route,q,mode,station,center):
    if not (route/'adjust.json').exists():return dict(confirmed=False)
    log=json.loads((route/'adjust.json').read_text())
    window=next((e for e in log if e['event']=='window_pass'),None)
    if window is None:return dict(confirmed=False)
    samples=[e for e in log if e['event']=='verify_sample' and window['begin']<=e['t']<=window['t']]
    lookup={(e['t'],e['view']):e['round'] for e in log if e['event']=='view_sample'}
    codes=[]
    for e in samples:
        p=route/f"look{lookup[e['t'],e['view']]}"/f"{e['view']}.png"
        image=cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR)
        code,_=mounted_tag(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),close_view=True,extra_scale=e.get('extra_scale',False))
        codes.append(code)
    lo,hi=(round(window[k]/.02)-1 for k in ('begin','t'))
    true_range=100*np.linalg.norm(q[lo:hi+1,:2]-center,axis=1)
    pose_only=bool(np.all(mode[lo:hi+1]=='pose'))
    max_range=float(max(true_range))
    times=[e['t'] for e in samples]
    confirmed=bool(len(codes)>=6 and len(times)==len(set(times)) and times==sorted(times)
                   and times[-1]-times[0]>=.999999 and all(c==station for c in codes) and pose_only
                   and all(e['reason']=='accepted' and e['range_m']<=.065 for e in samples)
                   and window['t']-window['begin']>=.999999 and max_range<=6.5)
    return dict(confirmed=confirmed,codes=codes,window_max_true_cm=max_range,pose_only=pose_only)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args()
    cases={'clear':'B_return_J1_confirmed','hidden':'B_return_J1_missing','dropout':'B_return_mid_scan_unknown'}
    rows={}
    for name,want in cases.items():
        if not (a.folder/name/'result.json').exists():continue
        row=verify(a.folder/name)
        row['passed']=bool(row['reason']==want and row['continuous_departure'] and row['terminal_pose']
                           and not row['floor_mismatches'] and
                           (row['confirmed'] and row['walk_ticks']>0 if name=='clear'
                            else not row['confirmed'] and row.get('final_attempt_walk_ticks')==0
                            and (name!='dropout' or not row['walk_ticks'])))
        rows[name]=row
    (a.folder/'audit.json').write_text(json.dumps(rows,indent=2)+'\n')
    print({name:[row['reason'],row['passed']] for name,row in rows.items()})
    raise SystemExit(0 if rows.keys()==cases.keys() and all(row['passed'] for row in rows.values()) else 2)

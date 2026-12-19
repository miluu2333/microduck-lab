"""Verify the continuous alignment trial against saved images and raw trajectory."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from mount_bench import mounted_tag
from station_odom_audit import audit

EXPECT={'clear':'B_visual_arrival','hide_plate':'B_adjust_marker_missing',
        'station_depth_dropout':'B_adjust_floor_unknown'}


def verify(folder):
    row=audit(folder)
    endpoint=folder/'branch/B'
    events=json.loads((endpoint/'adjust.json').read_text())
    starts=[i for i,e in enumerate(events) if e['event'] in ('turn_start','pulse')]
    guards=[]
    prev=-1
    for i in starts:
        order=[e['event'] for e in events[prev+1:i]]
        last_floor=next((e for e in reversed(events[prev+1:i]) if e['event']=='floor'),{})
        guards.append('observation' in order and last_floor.get('state')=='clear' and 'odometry' in order)
        prev=i
    row['commands']=[events[i]['event'] for i in starts]
    row['fresh_guards']=all(guards)
    turn_stops=[e for e in events if e['event']=='turn_stop']
    row['turns']=[{k:e[k] for k in ('goal_deg','change_deg','ticks','brake')} for e in turn_stops]
    row['turns_held']=all(e['result']=='aligned' and e['brake']['result']=='held' for e in turn_stops)
    window=next((e for e in events if e['event']=='window_pass'),None)
    row['images']=[]
    if window:
        samples=[e for e in events if e['event']=='verify_sample' and window['begin']<=e['t']<=window['t']]
        lookup={(e['t'],e['view']):e['round'] for e in events if e['event']=='view_sample'}
        for e in samples:
            path=endpoint/f"look{lookup[e['t'],e['view']]}"/f"{e['view']}.png"
            img=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
            code,_=mounted_tag(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),close_view=True)
            row['images'].append(dict(code=code,range_cm=100*e['range_m'],view=e['view']))
        lo,hi=(round(window[k]/.02)-1 for k in ('begin','t'))
        with np.load(folder/'trajectory.npz') as tr:
            xy=tr['qpos'][lo:hi+1,:2]
            row['window_pose_only']=bool((tr['mode'][lo:hi+1]=='pose').all())
        row['window_drift_cm']=float(100*np.linalg.norm(xy-xy[0],axis=1).max())
    expected=EXPECT[folder.name]
    verified=bool(row['windows'] and row['windows'][0]['seconds']>=.999999 and
                  row['windows'][0]['max_true_cm']<=8 and len(row['images'])>=6 and
                  all(e['code']=='B' and e['range_cm']<=6.5 for e in row['images']) and
                  row['window_pose_only'] and row['window_drift_cm']<=2)
    row['passed']=bool(row['reason']==expected and row['fresh_guards'] and row['turns_held'] and
                       (verified and row['commands']==['turn_start','pulse'] if folder.name=='clear'
                        else not row['commands'] and not row['walk_after_first_view'] and not window))
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args()
    report={k:verify(a.folder/k) for k in EXPECT}
    (a.folder/'independent_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    for name,row in report.items():print(name,row['reason'],row['passed'])
    raise SystemExit(0 if all(r['passed'] for r in report.values()) else 2)

"""Independent fixture-coordinate audit of the optional station alignment branch."""
import argparse,json,math
from pathlib import Path
import numpy as np
from station_adjust import run
CASES=[('nominal',-.23,0,'none'),('offset',-.235,.01,'none'),('different',-.225,-.007,'none'),('lost',-.23,0,'lost'),('no_depth',-.23,0,'depth_dropout')]
HOLDOUT=[('unseen_left',-.24,.014,'none'),('unseen_right',-.218,-.01,'none'),('blank',-.225,-.007,'blank_plate')]
def check(out,cases=CASES):
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for key,x,y,fault in cases:
        d=out/key;r=run(d,x,y,fault);logs=json.loads((d/'adjust.json').read_text()) if (d/'adjust.json').exists() else [];e=r['events'][-1];dist=math.hypot(e['x'],e['y']);pulses=sum(i['event']=='pulse' for i in logs);t=np.load(d/'trajectory.npz');settle=next((v['tick'] for v in r['events'] if v['event']=='settled'),None);obs=[v for v in logs if v['event']=='observation'];passed_windows=[v for v in logs if v['event']=='window_pass'];hold=bool(passed_windows and e['t']-passed_windows[-1]['begin']>=.999999 and np.max(np.linalg.norm(t['qpos'][int(round(passed_windows[-1]['begin']/.02))-1:,:2],axis=1))<=.08);walk=None if settle is None else int(sum(t['mode'][settle:]=='walk'))
        expected={'blank_plate':'adjust_marker_missing','lost':'adjust_marker_missing','depth_dropout':'adjust_floor_unknown','none':'visual_arrival'}[fault];ok=r['reason']==expected and (dist<=.08 and hold if fault=='none' else pulses==0 and walk==0);row=dict(case=key,reason=r['reason'],center_cm=round(dist*100,2),pulses=pulses,held_inside=hold,walk_ticks_after_first_stop=walk,passed=bool(ok));rows.append(row);(out/'matrix.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
    return all(r['passed'] for r in rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--holdout',action='store_true');a=p.parse_args();raise SystemExit(0 if check(a.out,HOLDOUT if a.holdout else CASES) else 2)

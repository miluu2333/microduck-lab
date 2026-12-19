"""Audit post-loss camera recovery separately from verified station arrival."""
import argparse,json,math
from pathlib import Path
import numpy as np
from station_recover import run
CASES=[('natural','clear',True),('hidden','tag_hidden',True),('dark','occluded',True),('depth','clear',False)]

def check(out):
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for key,case,depth_ok in CASES:
        d=out/key;r=run(d,case,depth_ok);f=d/'recover/events.json';events=json.loads(f.read_text()) if f.exists() else [];s=next((v for v in r['events'] if v['event']=='settled'),None);q=np.load(d/'trajectory.npz');walks=np.flatnonzero(q['mode']=='walk');after=walks[walks>=s['tick']] if s else []
        lock=next((v for v in events if v['event']=='locked'),None);fresh=[v for v in events if v['event']=='frame' and s and v['tick']>s['tick'] and v.get('estimate') and v['estimate']['code']=='S'];pair=bool(lock and len(fresh)>=2 and fresh[-1]['tick']-fresh[-2]['tick']>=10);floor=next((v for v in events if v['event']=='floor'),None);approved=bool(pair and floor and floor['ready'] and floor['state']=='clear' and floor['tick']>=lock['tick']);held=any(v['event']=='stopped' and v['audit']['result']=='held' for v in events);actual=100*float(np.linalg.norm(q['qpos'][-1,:2]));recovered=bool(s and ((approved and len(after)>0 and after[0]>=floor['tick'] and held) if key=='natural' else (not approved and len(after)==0 and r['reason']==('recovery_floor_rejected' if key=='depth' else 'recovery_no_lock'))));arrived=bool(r['reason']=='visual_arrival' and actual<=8) if key=='natural' else None
        row=dict(case=key,reason=r['reason'],two_fresh_frames=pair,floor_clear=approved,walk_policy_ticks_after_settle=len(after),recovery_gate=recovered,arrival_gate=arrived,final_cm=round(actual,2));rows.append(row);(out/'matrix.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
    return all(r['recovery_gate'] and r['arrival_gate'] is not False for r in rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);raise SystemExit(0 if check(p.parse_args().out) else 2)

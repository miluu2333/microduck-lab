"""One entry point for five S approaches and three recovery vetoes (simulation)."""
import argparse,json
from pathlib import Path
import numpy as np
from station_recover import run
CASES=[('nominal',-.23,0,'clear',True),('offset',-.235,.01,'clear',True),('different',-.225,-.007,'clear',True),('left',-.24,.014,'clear',True),('right',-.218,-.01,'clear',True),('hidden',-.24,.014,'tag_hidden',True),('dark',-.24,.014,'occluded',True),('depth',-.24,.014,'clear',False)]

def check(out):
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for key,x,y,case,depth_ok in CASES:
        d=out/key;r=run(d,case,depth_ok,x,y,feedback=True);q=np.load(d/'trajectory.npz');ts=q['time'];rad=np.linalg.norm(q['qpos'][:,:2],axis=1);clock=bool(np.allclose(ts,np.arange(1,len(ts)+1)*.02,rtol=0,atol=1e-8));p=d/'adjust.json';logs=json.loads(p.read_text()) if p.is_file() else [];hold=next((v for v in reversed(logs) if v['event']=='window_pass'),None);peak=None;frames=0;good=False
        if hold:
            a,z=hold['begin'],hold['t'];mask=(ts>=a-1e-8)&(ts<=z+1e-8);peak=float(max(rad[mask]));vs=[v for v in logs if v['event']=='verify_sample' and a-1e-8<=v['t']<=z+1e-8];frames=len(vs);good=z-a>=.999999 and frames>=6 and all(v['reason']=='accepted' and v['decoded']==v['near']=='S' and v['range_m']<=.065 for v in vs)
        settle=next((e['tick'] for e in r['events'] if e['event']=='settled'),None);walk=int(sum(q['mode'][settle:]=='walk')) if settle is not None else None;expected='visual_arrival' if case=='clear' and depth_ok else ('recovery_floor_rejected' if not depth_ok else 'recovery_no_lock');ok=clock and r['reason']==expected and ((good and peak<=.08 and rad[-1]<=.08) if expected=='visual_arrival' else walk==0);row=dict(case=key,status=r['reason'],final_cm=round(100*rad[-1],2),window_max_cm=None if peak is None else round(100*peak,2),frames=frames,walk_policy_ticks_after_settle=walk,passed=bool(ok));rows.append(row);(out/'matrix.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
    return all(r['passed'] for r in rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);raise SystemExit(0 if check(p.parse_args().out) else 2)

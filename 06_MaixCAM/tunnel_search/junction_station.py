"""Three short J1 approaches from existing corridors; no controller access to POI."""
import argparse,json,math
from pathlib import Path
import numpy as np
from mounted_approach import trial
from station_recover import recover
from station_adjust import sequence
from physical_field import POI
CASES=[('from_S',0,'J1'),('from_A',-90,'J1'),('from_B',90,'J1'),('wrong_task_id',0,'A')]

def check(out):
    out.mkdir(parents=True,exist_ok=False);center=np.array(POI['J1']);rows=[]
    for key,deg,expect in CASES:
        d=out/key;az=math.radians(deg);x,y=center-.23*np.array([math.cos(az),math.sin(az)])
        r=trial(d,'clear',x,y,initial_yaw=az,expected_id=expect,brake_mode='zero20',after_loss=lambda o,c,b,k:recover(o,c,b,k,feedback=True),after_settle=lambda o,c,b,k:sequence(o,c,b,k));q=np.load(d/'trajectory.npz');ts=q['time'];rad=np.linalg.norm(q['qpos'][:,:2]-center,axis=1);clock=np.allclose(ts,np.arange(1,len(ts)+1)*.02,rtol=0,atol=1e-8);p=d/'adjust.json';logs=json.loads(p.read_text()) if p.is_file() else [];hold=next((v for v in reversed(logs) if v['event']=='window_pass'),None);peak=None;good=False;samples=0
        if hold:
            a,z=hold['begin'],hold['t'];mask=(ts>=a-1e-8)&(ts<=z+1e-8);peak=float(max(rad[mask]));vs=[v for v in logs if v['event']=='verify_sample' and a-1e-8<=v['t']<=z+1e-8];samples=len(vs);good=z-a>=.999999 and samples>=6 and all(v['reason']=='accepted' and v['decoded']==v['near']==expect and v['range_m']<=.065 for v in vs)
        seen=[f['obs']['code'] for f in r['frames'] if f['obs']];walk=int(sum(q['mode']=='walk'));ok=clock and ((r['reason']=='visual_arrival' and good and peak<=.08 and rad[-1]<=.08) if expect=='J1' else (r['reason']=='unexpected_marker' and walk==0 and seen==['J1']));row=dict(case=key,expected=expect,seen=sorted(set(seen)),status=r['reason'],final_cm=round(100*rad[-1],2),window_max_cm=None if peak is None else round(100*peak,2),samples=samples,walk_policy_ticks=walk,passed=bool(ok));rows.append(row);(out/'matrix.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
    return all(r['passed'] for r in rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);raise SystemExit(0 if check(p.parse_args().out) else 2)

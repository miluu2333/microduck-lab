"""Independent audit of two completed continuous S -> J1 test runs."""
import argparse,json
from pathlib import Path
import numpy as np
from physical_field import POI

def audit(d,blocked):
    r=json.loads((d/'result.json').read_text());q=np.load(d/'trajectory.npz');t=q['time'];xy=q['qpos'][:,:2];events=r['events'];windows={}
    for key in ('S','J1'):
        f=d/key/'adjust.json'
        if not f.exists():continue
        log=json.loads(f.read_text());w=next((v for v in reversed(log) if v['event']=='window_pass'),None)
        if w is None:continue
        mask=(t>=w['begin']-1e-8)&(t<=w['t']+1e-8);peak=float(np.linalg.norm(xy[mask]-POI[key],axis=1).max());vs=[v for v in log if v['event']=='verify_sample' and w['begin']-1e-8<=v['t']<=w['t']+1e-8];windows[key]=dict(max_cm=round(100*peak,3),samples=len(vs),ok=bool(len(vs)>=6 and peak<=.08 and w['t']-w['begin']>=.999999 and all(v['decoded']==v['near']==key and v['range_m'] is not None and v['range_m']<=.065 and v['reason']=='accepted' for v in vs)))
    clock=bool(len(t)>0 and np.allclose(t,np.arange(1,len(t)+1)*.02,atol=1e-8,rtol=0));halt=next(v for v in events if v['event']=='stop');st=json.loads((d/'steps.json').read_text());landing=bool(len(st)==r['steps'] and len(st)>0 and all(a['foot']!=b['foot'] for a,b in zip(st,st[1:])));names=[v['event'] for v in events];specific=(r['reason']=='corridor_blocked' and 'corridor_blocked' in names and 'end_check' not in names and 'J1' not in windows and not np.any(q['mode'][halt['tick']:]=='walk')) if blocked else (r['reason']=='visual_arrival' and 'junction_trigger' in names and windows.get('J1',{}).get('ok') and r['end_error_cm']<=8);ok=bool(clock and r['same_data'] and windows.get('S',{}).get('ok') and halt['result']=='held' and landing and specific);return dict(case=d.name,passed=ok,status=r['reason'],steps=r['steps'],seconds=r['seconds'],clock=clock,windows=windows,brake_peak_cm=halt['peak_cm'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('clear',type=Path);p.add_argument('blocked',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[audit(a.clear,False),audit(a.blocked,True)];a.out.write_text(json.dumps(rows,indent=2));print(rows);raise SystemExit(0 if all(r['passed'] for r in rows) else 2)

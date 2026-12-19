"""Reproduce the five integrated braking cases; arrival is a separate gate."""
import argparse,json,math
from pathlib import Path
from mounted_approach import trial
CASES=[('normal','clear',-.23,0,.175,12),('offset','clear',-.235,.01,.175,12),('late_loss','clear',-.23,0,.085,12),('mid_hide','tag_hidden',-.235,.01,.085,28),('early_hide','tag_hidden',-.23,0,.175,12)]

def check(out,replay=False):
    if not replay:out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for key,case,x,y,near,ft in CASES:
        d=out/key
        r=json.loads((d/'result.json').read_text()) if replay else trial(d,case,x,y,near=near,brake_mode='zero20',fault_tick=ft)
        a=json.loads((d/'brake.json').read_text());s=next((e for e in r['events'] if e['event']=='settled'),None);center=None if not s else math.hypot(s['x'],s['y']);arrival=key in ('normal','offset');expected='marker_reconfirmed' if arrival else 'lost_marker';held=a['result']=='held' and s is not None and r['reason']==expected
        rows.append(dict(case=key,reason=r['reason'],held=held,center_cm=None if center is None else round(center*100,2),arrival_pass=bool(held and center<=.08) if arrival else None))
    (out/'acceptance.json').write_text(json.dumps(rows,indent=2));return all(r['held'] and r['arrival_pass'] is not False for r in rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--audit-existing',action='store_true');a=p.parse_args();raise SystemExit(0 if check(a.out,a.audit_existing) else 2)

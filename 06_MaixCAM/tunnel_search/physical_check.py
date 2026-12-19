"""Run the planner against CPU physics and audit evidence, not just status strings."""
import argparse,json,math
from pathlib import Path
from physical_field import run,POI
EXPECTED={'target':('found','B'),'absent':('not_found','observed_scope_complete'),'blocked':('incomplete','depth_blocked'),'depth_lost':('incomplete','depth_unknown'),'depth_replayed':('incomplete','depth_replayed'),'bad_marker':('incomplete','marker_unverified'),'dark_rgb':('incomplete','unresolved_observations'),'cancel':('cancelled','operator_stop')}
def audit(case,out):
    r=run(case,out); rec=json.loads((out/'touchdowns.json').read_text()); seq=[s['depth_seq'] for s in rec]; pts=[s for s in rec if s['arrived']]; route=r['route'][1:];last=[s['foot'] for s in rec]; evidence=(out/'evidence.ppm').is_file()
    gates={'outcome':(r['status'],r['reason'])==EXPECTED[case], 'settled':r['settled'] and not r['reason_detail'], 'receipts':len(rec)==len(route)==r['steps'] and all(math.dist((s['x'],s['y']),p)<1e-8 for s,p in zip(rec,route)), 'progress':all(s['forward_m']>=.006 for s in rec),'alternation':all(a!=b for a,b in zip(last,last[1:])), 'depth_seq':all(b>a for a,b in zip(seq,seq[1:])), 'zone':all(math.dist((s['x'],s['y']),POI[s['to']])<=.085 for s in pts),'image':evidence==(case=='target')}
    if case in ('blocked','depth_lost','depth_replayed','cancel'):gates['no_extra_step']=r['steps']==(5 if case=='cancel' else 4)
    if case=='absent':gates['coverage']=set(r['checked'])==set(POI)
    if case=='target':gates['ordered_markers']=[s['to'] for s in pts]==['J1','A','J1','B']
    return dict(case=case,status=r['status'],reason=r['reason'],detail=r['reason_detail'],steps=r['steps'],seconds=round(r['sim_seconds'],2),gates=gates,passed=all(gates.values()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);d=p.parse_args().out;d.mkdir(parents=True,exist_ok=False);rows=[]
    for case in EXPECTED:
        row=audit(case,d/case);rows.append(row);(d/'matrix.json').write_text(json.dumps(rows,indent=2));print(case,row['passed'],row['reason'],row['detail'],row['steps'],flush=True)
    raise SystemExit(not all(r['passed'] for r in rows))

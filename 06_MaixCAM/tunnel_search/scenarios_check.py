"""Run all documented field scenarios; preserve evidence even on expectation failure."""
import argparse,json
from pathlib import Path
from demo import run
from sim_field import SCENARIOS
EXPECTED={'target':('found','B'),'absent':('not_found','observed_scope_complete'),'depth_lost':('incomplete','depth_unknown'),'depth_replayed':('incomplete','depth_replayed'),'blocked':('incomplete','depth_blocked'),'bad_marker':('incomplete','marker_unverified'),'rgb_lost':('incomplete','unresolved_observations'),'dark_rgb':('incomplete','unresolved_observations'),'rgb_transient':('incomplete','unresolved_observations'),'cancel':('cancelled','operator_stop')}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);d=p.parse_args().out;d.mkdir(parents=True,exist_ok=False);assert set(SCENARIOS)==set(EXPECTED);rows=[]
    for case in SCENARIOS:
        result=run(case,'寻找红色标志',d/case);row={k:result[k] for k in ('scenario','status','reason','steps','stop_calls')};row['pass']=(row['status'],row['reason'])==EXPECTED[case] and row['stop_calls']>=1;rows.append(row)
    (d/'index.json').write_text(json.dumps(rows,indent=2));print(f'{sum(r["pass"] for r in rows)}/{len(rows)}');raise SystemExit(not all(r['pass'] for r in rows))

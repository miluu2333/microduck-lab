"""Run independent placements and negative controls. Never reuse an output folder."""
import argparse,json
from pathlib import Path
from sensor_field import run
CASES={'target_A':('found','A'),'target_B':('found','B'),'absent':('not_found','observed_scope_complete'),'hidden_sign':('incomplete','marker_unverified'),'barrier':('incomplete','depth_blocked'),'unlit':('incomplete','marker_unverified')}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);folder=p.parse_args().out;folder.mkdir(parents=True,exist_ok=False);rows=[]
    for case,expected in CASES.items():
        dest=folder/case;r=run(case,dest);obs=json.loads((dest/'observations.json').read_text());hits=[o for o in obs if o.get('near_candidate')];signs=[o['sign'] for o in obs if 'sign' in o];g={'outcome':(r['status'],r['reason'])==expected,'stopped':r['settled'] and not r['fault'],'evidence':(dest/'evidence.ppm').exists()==(expected[0]=='found')}
        if expected[0]=='found':g['two_frames']=len(hits)>=2 and hits[-1]['t']>hits[-2]['t'] and hits[-1]['near_candidate']==hits[-2]['near_candidate'] and signs[-1]==expected[1]
        else:g['no_red']=not hits
        if case=='absent':g['coverage']=set(r['checked'])=={'S','J1','A','B'} and signs[-1]=='S'
        if case=='unlit':g['never_moved']=r['steps']==0
        if case=='barrier':g['ended_at_obstacle']=obs[-1].get('state')=='blocked'
        rows.append(dict(case=case,status=r['status'],reason=r['reason'],steps=r['steps'],signs=signs,tests=g,passed=all(g.values())));(folder/'matrix.json').write_text(json.dumps(rows,indent=2));print(case,r['steps'],rows[-1]['passed'],flush=True)
    raise SystemExit(not all(row['passed'] for row in rows))

"""Local navigation acceptance. Changed geometry is injected into the simulator only."""
import argparse,json,math
from pathlib import Path
from local_field import run
CASES=[('target_A','A'),('target_B','B'),('absent','observed_scope_complete'),('barrier','depth_blocked'),('unlit','marker_unverified'),('hidden_sign','depth_blocked'),('changed_B','B'),('changed_absent','observed_scope_complete'),('gyro_bias_B','B')]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);d=p.parse_args().out;d.mkdir(parents=True,exist_ok=False);rows=[]
    for name,want in CASES:
        folder=d/name;case='target_B' if name in ('changed_B','gyro_bias_B') else 'absent' if name=='changed_absent' else name;layout={'west_delta':.22,'east_delta':-.14} if name.startswith('changed_') else {};bias=.001 if name=='gyro_bias_B' else 0.;r=run(case,folder,bias,layout);rec=json.loads((folder/'receipts.json').read_text());obs=json.loads((folder/'observations.json').read_text());arr=[v['observed'] for v in rec if v['arrived']];signs=[v['sign'] for v in obs if 'sign' in v];err=max((abs(math.degrees(math.remainder(v['estimated_yaw']-v['audit_true_yaw'],2*math.pi))) for v in rec),default=0)
        status='found' if want in ('A','B') else 'not_found' if case=='absent' else 'incomplete';g=dict(outcome=(r['status'],r['reason'])==(status,want),settled=r['settled'],arrivals_reverified=arr==signs[1:],two_frames=(sum(bool(x.get('near_candidate')) for x in obs)>=2) if status=='found' else not (folder/'evidence.ppm').exists())
        if name=='changed_B' and r['reason']=='between_markers':
            f=r['finding'];g['outcome']=r['status']=='found' and not f['at_marker'] and (f['last_verified_marker'],f['travel_port'],f['view_port'])==('J1','E','E') and all((folder/p).exists() for p in f['frames'])
        if case=='absent':g['coverage']=set(r['checked'])=={'S','A','J1','B'} and signs[-1]=='S'
        if name=='unlit':g['no_steps']=r['steps']==0
        rows.append(dict(name=name,case=case,layout=layout,gyro_bias_rad_s=bias,status=r['status'],reason=r['reason'],steps=r['steps'],arrivals=arr,signs=signs,peak_yaw_error_deg=round(err,2),checks=g,passed=all(g.values())));(d/'matrix.json').write_text(json.dumps(rows,indent=2));print(name,r['status'],r['reason'],r['steps'],g,flush=True)
    raise SystemExit(not all(row['passed'] for row in rows))

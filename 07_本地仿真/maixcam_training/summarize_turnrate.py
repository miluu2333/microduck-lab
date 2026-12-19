"""Conservative paired release gate for a single simulator seed, never a hardware gate."""
import argparse,json,math,statistics
from pathlib import Path

def summarize(folder):
    p=json.loads((folder/'paired.json').read_text());j=json.loads((folder/'junction90.json').read_text());export_error=p.pop("onnx_export_max_abs_error");assert len(p)==2 and set(p)==set(j)
    models=[]
    for name,rows in p.items():
        turns=[r for r in rows if r['scenario'] in ('left','right')];q=j[name];assert len(q)==24
        models.append(dict(checkpoint=name,passed={r['scenario']:r['passed'] for r in rows},
                           turn_error_deg=round(statistics.mean(abs(r['yaw_deg']-(1 if r['scenario']=='left' else -1)*math.degrees(.6*5)) for r in turns),2),
                           turn_drift_cm=max(r['drift_cm'] for r in turns),junction_passed=sum(r['passed'] for r in q),
                           junction_median_error_deg=round(statistics.median(abs(r['end_error_deg']) for r in q),2)))
    b,c=models
    gates=dict(less_yaw_error=c['turn_error_deg']<b['turn_error_deg'],non_regression=all(c['passed'][n]>=v for n,v in b['passed'].items()),no_worse_drift=c['turn_drift_cm']<=b['turn_drift_cm'],junction_complete=c['junction_passed']==24)
    return dict(onnx_export_max_abs_error=export_error,models=models,gates=gates,decision='eligible_for_more_simulation' if all(gates.values()) else 'keep_baseline',hardware_approved=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder',type=Path);d=a.parse_args().folder;r=summarize(d);(d/'decision.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))


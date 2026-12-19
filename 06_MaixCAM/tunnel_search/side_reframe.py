"""Offline optical diagnosis only, no walking or joint command authorization."""
import argparse,json,itertools
from pathlib import Path
import mujoco as mj,numpy as np
from mount_bench import Bench
from footprint_gaze import live_measure

def run(d,out):
    out.mkdir(parents=True,exist_ok=False)
    frames=[e for e in json.loads((d/'result.json').read_text())['events'] if e['event']=='floor_recheck'];ticks=[frames[i]['tick'] for i in [0,len(frames)//2,-1]]
    with np.load(d/'trajectory.npz') as tr:q=tr['qpos']
    b=Bench(None);rows=[]
    try:
        for yaw,roll,head in itertools.product((-15,0,15),(-12,0,12),(65,75,85)):
            vals=[]
            for tick in ticks:
                b.d.qpos[:]=q[tick-1];b.d.qpos[b.addr]=np.deg2rad([20,head,yaw,roll]);mj.mj_forward(b.m,b.d);vals.append(live_measure(b))
            rows.append(dict(joints=[20,head,yaw,roll],cells=[v['cells'] for v in vals],ok=all(v['state']=='clear' for v in vals)))
    finally:b.close()
    result=dict(ticks=ticks,fixture='frozen base, no dynamics',rows=rows);(out/'grid.json').write_text(json.dumps(result,indent=2));print([r for r in rows if r['ok']])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();run(a.input,a.out)

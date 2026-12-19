"""Independent acceptance replay: no simulator, no training or real actuator IO."""
from pathlib import Path
import json, math
import numpy as np

HERE=Path(__file__).resolve().parent
read=lambda path:json.loads(path.read_text(encoding='utf-8'))
config=read(HERE/'course.json')
gate=config['gates']
dt=config['dt_s']

def first_hold(errors, band, duration):
    n=math.ceil(duration/dt)
    if len(errors)<n: return None
    ok=np.abs(errors)<=band
    idx=np.flatnonzero(np.convolve(ok.astype(int),np.ones(n,dtype=int),'valid')==n)
    return round(float((idx[0]+1)*dt),3) if len(idx) else None


def main():
    raw=np.load(HERE.parent/'moving.npz')
    report=[]
    for r in read(HERE.parent/'moving.json'):
        a=raw[str(r['trace'])]
        key=r['case']
        item=dict(trace=r['trace'],case=key,friction=r['friction'])
        if key in ['left','right']:
            sign=1 if key=='left' else -1
            yaw=a[100:,4]
            err=(yaw-15*sign+180)%360-180
            t=first_hold(err,gate['settle_band_deg'],gate['hold_s'])
            overshoot=float(max(0,(sign*err).max()))
            travel=float(a[-1,1]-a[99,1])
            item.update(overshoot_deg=round(overshoot,2),entry_s=t,mae_final_deg=round(float(abs(err[-50:]).mean()),2),
                        forward_m=round(travel,3),pass_step=bool(not r['fell'] and travel>.1 and t is not None and t<=gate['settle_s'] and overshoot<=gate['overshoot_deg']))
        elif key=='vision' and r['curvature']==0:
            t=first_hold(a[:,2],gate['recover_band_m'],gate['recover_hold_s'])
            item.update(initial_cm=r['initial_y']*100,entry_s=t,p95_cm=round(float(np.percentile(abs(a[:,2]),95)*100),2),end_cm=r['end_offset_cm'])
        else: continue
        report.append(item)
    assert len(report)==8 and all(not row['pass_step'] for row in report if 'pass_step' in row)
    out=dict(source='../moving.npz',note='Old Swizzle baseline; single trials, not candidate data',cases=report)
    (HERE/'baseline_gates.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    for row in report: print(row)

if __name__=='__main__': main()

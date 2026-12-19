"""Continuous station handoff: named cases plus independent trajectory audit."""
import argparse,json,html
from pathlib import Path
import numpy as np
from walk_scan_check import run
CASES=[('normal',-.23,0,False),('dark_after_brake',-.23,0,True),('offset',-.25,.02,False),('nearer',-.19,-.01,False),('unseen',-.215,.012,False)]

def check(out):
    out.mkdir(parents=True,exist_ok=False);cases=[]
    for key,start,y,blind in CASES:
        d=out/key;r=run(d,start,y,blind);ev={v['event']:v for v in r['events']};t=np.load(d/'trajectory.npz');sc=ev.get('scan_end',{}).get('tick');n=0 if sc is None else int(sum(t['mode'][sc:]=='walk'));clock=len(t['time'])==r['physics_ticks'] and np.allclose(t['time'],.02*np.arange(1,len(t['time'])+1),atol=1e-8,rtol=0);w=ev.get('window_end',{});views=json.loads((d/'views.json').read_text()) if (d/'views.json').exists() else []
        marker=[v['near_sign'] for v in views if v['view'].startswith('up') and v['near_sign']];floor=bool(views and views[-1]['view']=='departure_floor' and views[-1]['reason']=='ready' and views[-1]['clearance']=='clear');ok=sc is not None and clock and r['continuous_clock'] and (not marker and n==0 and r['reason']=='unconfirmed_marker' if blind else set(marker)=={'S'} and floor and n==80 and w.get('forward_m',0)>.08 and len(w.get('alternating_landings',[]))>=3 and 'final_stand' in ev and r['reason']=='restart_verified');row=dict(case=key,reason=r['reason'],marker=marker,forward_m=w.get('forward_m'),landings=len(w.get('alternating_landings',[])),resume_ticks=n,passed=bool(ok));cases.append(row);print(row,flush=True);(out/'matrix.json').write_text(json.dumps(cases,indent=2))
    page=['<!doctype html><meta charset=utf-8><title>MicroDuck 连续到站</title><style>body{max-width:900px;margin:2em auto;font:17px/1.6 system-ui} img{width:160px}</style><h1>连续行走、驻站与再起步</h1><p>模拟上视相机触发刹车，头部相机复核站牌和起步前地面。未验证整条路线。</p>']
    for c in cases:
        key=c['case'];page.append(f'<h2>{key} · {c["reason"]}</h2><a href="{key}/result.json">切换事件</a> · <a href="{key}/trajectory.npz">物理轨迹</a><p>');page.extend(f'<img src="{key}/{p}.png" alt="{p}">' for p in ('trigger','up','departure_floor') if (out/key/(p+'.png')).exists());page.append('</p>')
    (out/'index.html').write_text(''.join(page),encoding='utf8');return all(c['passed'] for c in cases)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);raise SystemExit(0 if check(p.parse_args().out) else 2)

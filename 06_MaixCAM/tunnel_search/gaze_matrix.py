"""Offline audit; station coordinates used here only, not for camera decisions."""
import argparse,json,math,html
from pathlib import Path
import numpy as np
from mounted_approach import trial
CASES=[('nominal','clear',-.23,0.),('offset','clear',-.235,.01),('tag_only','tag_hidden',-.23,0.),('lights_out','occluded',-.23,0.),('never_seen','unlit',-.23,0.)]

def check(out):
    out.mkdir(parents=True,exist_ok=False);cases=[];page=['<!doctype html><meta charset=utf-8><title>头部相机停车测试</title><style>body{max-width:880px;margin:2em auto;font:17px/1.5 system-ui} img{width:160px}</style><h1>头部相机停车测试</h1><p>仅验证短距接近。能读牌、能稳停和真正到站分别计分；这些测试不授权实机运动。</p>']
    for key,case,x,y in CASES:
        d=out/key;r=trial(d,case,x,y);events={v['event']:v for v in r['events']};t=np.load(d/'trajectory.npz');mode=t['mode'];clock=np.allclose(t['time'],.02*np.arange(1,len(mode)+1),atol=1e-8,rtol=0);brake=next((v for v in r['events'] if v['event'].startswith('brake_')),None);stop=events.get('settled');after=int(sum(mode[brake['tick']:]=='walk')) if brake else None;dist=math.hypot(stop['x'],stop['y']) if stop else None;fault=events.get('tag_hidden') or events.get('blackout');delay=round(brake['t']-fault['t'],3) if fault and brake else None
        if case=='clear':ok=r['reason']=='marker_reconfirmed' and after==0 and stop and all(stop['feet'])
        elif case=='unlit':ok=r['reason']=='never_acquired' and not np.any(mode=='walk')
        else:ok=r['reason']=='lost_marker' and after==0 and stop and all(stop['feet']) and delay is not None and 0<delay<=.121
        row=dict(case=key,reason=r['reason'],optical_gate=bool(ok and clock),at_station_8cm=bool(case=='clear' and ok and dist<=.08),walk_ticks=int(sum(mode=='walk')),brake_to_settle_s=round(stop['t']-brake['t'],3) if brake and stop else None,fault_to_brake_s=delay,center_error_m=dist);cases.append(row);print(row,flush=True)
        (out/'decision.json').write_text(json.dumps(cases,indent=2));page.append(f'<h2>{key} · {r["reason"]}</h2><p>{html.escape(str(row))}</p><a href="{key}/result.json">事件与测距</a> · <a href="{key}/trajectory.npz">物理轨迹</a><p>');page.extend(f'<img src="{key}/{p}.png" alt="{p}">' for p in ['lock','brake','up','up_retry2'] if (d/(p+'.png')).exists());page.append('</p>')
    (out/'index.html').write_text(''.join(page),encoding='utf8');return cases
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);rows=check(p.parse_args().out);raise SystemExit(0 if all(r['optical_gate'] for r in rows) and all(r['at_station_8cm'] for r in rows[:2]) else 2)

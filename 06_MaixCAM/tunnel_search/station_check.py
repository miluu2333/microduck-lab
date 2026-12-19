"""Frozen mounted-camera station benchmark. Does not authorize locomotion."""
import argparse,html,json
from pathlib import Path
from scan_strategy import scan,SEQUENCE

MODE='balance-3-.05-10'
VIEWS=[(k,40,-43,0) if k=='up' else (k,n,p,y) for k,n,p,y in SEQUENCE]
CASES=[('start','S','B',False,(0,0),0),('target','B','B',False,(0,0),0),
       ('absent','B',None,False,(0,0),0),('black','S','B',True,(0,0),0),
       ('start_offset','S','B',False,(.015,-.01),4),('target_offset','B','B',False,(-.01,.015),-4)]

def gates(rows,station,target,dark):
    ready={r['view']:r for r in rows if r['reason']=='ready'}
    def seen(view,field,value): return view in ready and ready[view][field]==value
    return dict(seven_views=[r['view'] for r in rows if r['reason']=='ready']==[v[0] for v in VIEWS],
                near_marker=seen('up','near_sign',None if dark else station),
                ahead_target=seen('ahead','red',not dark and station==target),
                ground=seen('down','clearance','clear' if station=='S' else 'blocked'))

HOLDOUT=[('opposite_start','S','B',False,(-.015,.01),-4),('opposite_absent','B',None,False,(.01,-.015),4),('offset_black','B',None,True,(.01,-.015),4)]

def run(out,cases_to_run=CASES):
    out.mkdir(parents=True,exist_ok=False);cases=[];page=['<!doctype html><meta charset=utf-8><title>MicroDuck 驻站七视角</title><style>body{max-width:980px;margin:2em auto;font:17px/1.6 system-ui} img{width:125px} figure{display:inline-block;margin:4px}</style><h1>MicroDuck｜自由机身驻站扫视</h1><p>固定配置，未闭环行走，未获准实机部署。图像顺序为前、上、下、左、中、右、回正。黑场应拒绝读牌。</p>']
    for key,station,target,dark,offset,yaw in cases_to_run:
        rows=scan(out/key,MODE,station,target,dark,offset,yaw,VIEWS);g=gates(rows,station,target,dark)
        case=dict(case=key,station=station,target=target,dark=dark,offset=offset,yaw_deg=yaw,gates=g,passed=all(g.values()),peak_cm=rows[-1]['max_drift_cm'],min_up=rows[-1]['min_up']);cases.append(case);print(case,flush=True)
        page+=['<h2>'+key+' · '+('通过' if case['passed'] else '未通过')+'</h2><p>最大漂移 '+str(case['peak_cm'])+' cm。<a href="'+key+'/views.json">逐视角记录</a></p>']
        for r in rows:
            view=html.escape(r['view']);page.append(f'<figure><img src="{key}/{view}.png"><figcaption>{view}</figcaption></figure>')
    report=dict(mode=MODE,sequence=VIEWS,cases=cases,station_gate=all(c['passed'] for c in cases),navigation_validated=False,hardware_approved=False)
    (out/'decision.json').write_text(json.dumps(report,indent=2));(out/'index.html').write_text(''.join(page),encoding='utf8');return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--holdout',action='store_true');a=p.parse_args();raise SystemExit(0 if run(a.out,HOLDOUT if a.holdout else CASES)['station_gate'] else 2)

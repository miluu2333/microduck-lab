"""Continuous short approach to station S. External upward rig triggers braking;
only the mounted camera can authorize resuming. No physical hardware access.
"""
import argparse,json,math
from pathlib import Path
import cv2,mujoco as mj,numpy as np
from mount_bench import Bench,mounted_tag
from physical_body import Body
from scan_strategy import scan_live,wrap
from sensor_scene import Rig
from station_check import MODE,VIEWS

def run(out,start=-.23,y=0.,blind=False):
    out.mkdir(parents=True,exist_ok=False);bench=Bench(None);b=Body(bench.m);bench.d=b.d;rig=Rig(b.m,b.d)
    b.d.qpos[:2]=[start,y];mj.mj_forward(b.m,b.d)
    events=[];report={'fixture_start':[start,y],'blind_after_braking':blind};data=b.d
    def mark(name,**info):
        events.append(dict(event=name,tick=len(b.log),**b.sample(),**info))
    def finish(reason):
        mark('end');report.update(reason=reason,events=events,physics_ticks=len(b.log),continuous_clock=(b.d is data and abs(b.d.time-.02*len(b.log))<1e-8),resume_ticks=sum(r['kind']=='walk' for r in b.log[report.get('resume_start',len(b.log)):]));(out/'result.json').write_text(json.dumps(report,indent=2));np.savez_compressed(out/'trajectory.npz',qpos=b.poses,time=[r['t'] for r in b.log],mode=[r['kind'] for r in b.log]);return report
    def safe(s):return s['up']>=.90 and .07<s['z']<.18
    try:
        mark('start');stable=0
        for _ in range(75):
            s=b.tick('pose');stable=stable+1 if all(s['feet']) and np.linalg.norm(b.d.qvel[:2])<.06 else 0
            if not safe(s):return finish('initial_unstable')
            if stable>=8:break
        else:return finish('initial_not_settled')
        mark('approach');stable=0;steer=0.;last_code=None
        for i in range(260):
            s=b.tick('walk',.15,float(np.clip(steer-2*s['heading'],-.6,.6)))
            if not safe(s):return finish('approach_unstable')
            if i%3:continue
            img=rig.image(s['x'],s['y'],.29,up=True);code,pts=mounted_tag(img)
            if code:
                dx,dy=pts.mean(axis=0)-[95.5,71.5];steer=float(np.clip(math.atan2(dy,max(12.,dx)),-.5,.5))
            stable=(stable+1 if code==last_code else 1) if code and math.hypot(dx,dy)<26 else 0
            last_code=code
            if stable>=2:
                mark('brake',trigger=code);cv2.imencode('.png',cv2.cvtColor(img,cv2.COLOR_RGB2BGR))[1].tofile(str(out/'trigger.png'));break
        else:return finish('no_brake_marker')
        stable=0
        for _ in range(100):
            s=b.tick('pose');stable=stable+1 if all(s['feet']) and np.linalg.norm(b.d.qvel[:2])<.06 and abs(b.d.qvel[5])<.3 else 0
            if not safe(s):return finish('brake_unstable')
            if stable>=6:break
        else:return finish('brake_timeout')
        mark('settled');
        if blind:
            b.m.light_diffuse[:]=0;b.m.light_ambient[:]=0;b.m.light_specular[:]=0;b.m.vis.headlight.active=0
        rows=scan_live(out,bench,b,MODE,s['x'],s['y'],s['heading'],VIEWS+[('departure_floor',-20,25,0)],retry_marker=True);mark('scan_end');v={r['view']:r for r in rows if r['reason']=='ready'}
        if not all(k in v for k in [row[0] for row in VIEWS]+['departure_floor']):return finish('scan_'+rows[-1]['reason'])
        if {r['near_sign'] for k,r in v.items() if k.startswith('up') and r['near_sign']}!={code}:return finish('unconfirmed_marker')
        if v['departure_floor']['clearance']!='clear':return finish('ground_not_clear')
        mark('resume');report['resume_start']=len(b.log);origin=b.d.qpos[:2].copy();az=b.sample()['heading'];air=[0,0];contact=[0,0];armed=[False,False];land=[]
        for i in range(80):
            s=b.tick('walk',.15,float(np.clip(2*wrap(az-b.sample()['heading']),-.6,.6)))
            if not safe(s):return finish('restart_unstable')
            for k,touch in enumerate(s['feet']):
                air[k]=0 if touch else air[k]+1;contact[k]=contact[k]+1 if touch else 0
                if air[k]>=2:armed[k]=True
                if armed[k] and contact[k]>=2:
                    armed[k]=False
                    if not land or land[-1]!=k:land.append(k)
        adv=float((b.d.qpos[:2]-origin)@np.array([math.cos(az),math.sin(az)]));mark('window_end',forward_m=adv,alternating_landings=land)
        stable=0
        for _ in range(100):
            s=b.tick('pose');stable=stable+1 if all(s['feet']) and np.linalg.norm(b.d.qvel[:2])<.06 and abs(b.d.qvel[5])<.3 else 0
            if not safe(s):return finish('end_brake_unstable')
            if stable>=6:break
        else:return finish('end_brake_timeout')
        mark('final_stand');return finish('restart_verified' if adv>.08 and len(land)>=3 else 'restart_no_progress')
    finally:rig.close();bench.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--start',type=float,default=-.23);p.add_argument('--y',type=float,default=0);p.add_argument('--blind',action='store_true');a=p.parse_args();r=run(a.out,a.start,a.y,a.blind);print(r['reason'],r['events']);raise SystemExit(0 if r['reason']==('unconfirmed_marker' if a.blind else 'restart_verified') and r['continuous_clock'] else 2)

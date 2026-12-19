"""Mounted depth S -> J1 experiment. Ideal lateral ranging only, simulated optics."""
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from balanced_stance import BalancedStance
from brake_controller import stop
from corridor_policy import correction,wrap
from footprint_gaze import live_measure
from mount_bench import Bench
from physical_body import Body
from sensor_scene import Rig
from station_adjust import sequence


def sides(rig,b):
    s=b.sample()
    mask=b.m.geom_bodyid!=0
    before=b.m.geom_group[mask].copy()
    try:
        b.m.geom_group[mask]=4
        return [float(np.quantile(rig.image(s['x'],s['y'],.24,s['heading']+a,depth=True)[63:81,84:108],.2))
                for a in (math.pi/2,-math.pi/2)]
    finally:b.m.geom_group[mask]=before


def run(out,case,wide_ticks=4,*,scan_stride=0,recheck=False,resume_lower_mm=10,after_junction=None,target=None,
        start_yaw_deg=0.,east_delta=0.):
    if not math.isfinite(start_yaw_deg) or abs(start_yaw_deg)>15:raise ValueError('invalid fixture yaw')
    out.mkdir(parents=True,exist_ok=False)
    cam=Bench(target,obstacle=case=='barrier',branch_barrier=case=='branch_barrier',east_delta=east_delta);b=Body(cam.m);cam.d=b.d;rig=None if scan_stride else Rig(b.m,b.d)
    if start_yaw_deg:
        angle=math.radians(start_yaw_deg)/2
        zrot=np.array([math.cos(angle),0.,0.,math.sin(angle)])
        mj.mju_mulQuat(b.d.qpos[3:7],zrot,b.d.qpos[3:7].copy())
        mj.mj_forward(b.m,b.d)
    fixture=dict(start_yaw_deg=start_yaw_deg,measured_heading_deg=math.degrees(b.sample()['heading']),
                 east_delta=east_delta,centers={k:b.d.geom('plate'+k).xpos[:2].tolist() for k in ('S','J1','A','B')})
    (out/'fixture.json').write_text(json.dumps(fixture,indent=2))
    events=[];frames=[];live=b.d
    def mark(event,**kv):events.append(dict(event=event,tick=len(b.log),**kv))
    def finish(reason):
        result=dict(case=case,reason=reason,wide_ticks=wide_ticks,scan_stride=scan_stride,recheck=recheck,resume_lower_mm=resume_lower_mm,same_data=b.d is cam.d is live,events=events)
        (out/'result.json').write_text(json.dumps(result,indent=2))
        (out/'frames.json').write_text(json.dumps(frames))
        np.savez_compressed(out/'trajectory.npz',qpos=b.poses,time=[r['t'] for r in b.log],mode=[r['kind'] for r in b.log])
        print(case,reason,len(frames),np.round(b.d.qpos[:2],3),flush=True)
        return reason
    try:
        if case=='hidden':
            for i in range(b.m.ngeom):
                n=b.m.geom(i).name or ''
                if n=='plateJ1' or n.startswith('tag1_'):b.m.geom_group[i]=5
        d=out/'S';d.mkdir()
        r=sequence(d,cam,b,'S');mark('S',result=r)
        if r!='visual_arrival':return finish('start_'+r)
        att=np.array([1.,0.,0.,0.])
        for row in b.log:mj.mju_quatIntegrate(att,np.asarray(row['gyro_avg']),.02)
        support=BalancedStance(b,3,.05,10);goal=np.deg2rad([20,75,0,0])
        ref=b.d.qpos[cam.addr].copy();trim=np.zeros(4);origin=b.d.qpos[:2].copy()
        ready=wide=walks=0;bias=0.;reason='timeout';next_scan=scan_stride;gaze_start=0;verify=False;good=0
        for i in range(2400 if scan_stride else 900):
            mj.mj_forward(b.m,b.d)
            walking=ready>=6
            if walking and verify:
                v=live_measure(cam)
                mark('floor_recheck',**v)
                if v['state']=='blocked':reason='blocked';break
                good=good+1 if v['state']=='clear' else 0
                if good>=3:verify=False
                else:walking=False
            w,x,y,z=att;yaw=math.atan2(2*(w*z+x*y),1-2*(z*z+y*y))
            wz=0.
            if walking:
                v=live_measure(cam)
                if case=='dropout' and walks==4:v=dict(state='unknown',cells=0,obstacle_pixels=0)
                row=dict(tick=len(b.log),**v);frames.append(row)
                if v['state']!='clear':
                    reason=v['state'];break
                if scan_stride and walks==next_scan:
                    from side_scan import scan_stopped
                    trigger=len(b.log);h=stop(b,'baseline');mark('scan_halt',start=trigger,**h)
                    if h['result']!='held':return finish('scan_stop_'+h['result'])
                    d=out/f'side{walks}';d.mkdir()
                    result=scan_stopped(d,cam,b);mark('side_scan',**result)
                    if not result['valid']:return finish('side_unknown')
                    left,right=result['ranges']
                    if min(left,right)>.9:
                        reason='scanned_opening';break
                    bias=correction(left,right)
                    for row in b.log[trigger:]:mj.mju_quatIntegrate(att,np.asarray(row['gyro_avg']),.02)
                    support=BalancedStance(b,3,.05,resume_lower_mm);ref=b.d.qpos[cam.addr].copy();trim.fill(0)
                    origin=b.d.qpos[:2].copy();ready=0;gaze_start=i;next_scan+=scan_stride
                    verify=recheck;good=0
                    continue
                if not scan_stride and walks%4==0:
                    left,right=sides(rig,b);row.update(left=left,right=right)
                    if not all(math.isfinite(a) and .02<a<4 for a in (left,right)):
                        reason='invalid_side';break
                    bias=correction(left,right)
                    wide=wide+1 if min(left,right)>.9 else 0
                    if wide>=1 and (wide-1)*4>=wide_ticks:
                        reason='opening';break
                wz=float(np.clip(3*wrap(bias-yaw)-.12*b.d.sensor('imu_ang_vel').data[2],-.6,.6))
            ref+=np.clip(goal-ref,-.014,.014)
            trim=np.clip(trim+.032*(ref-b.d.qpos[cam.addr]),-.32,.32)
            s=b.tick('walk' if walking else 'pose',.12 if walking else 0.,wz,
                     head_command=ref-b.zero[5:9],head_targets=np.clip(ref+trim,*cam.limits.T),
                     stand_ref=None if walking else support.targets(),walking_gaze=walking)
            mj.mju_quatIntegrate(att,np.asarray(s['gyro_avg']),.02)
            if walking:walks+=1
            if s['up']<.90 or not .07<s['z']<.18:
                reason='unstable';break
            if not walking:
                if np.linalg.norm(b.d.qpos[:2]-origin)>.08:
                    reason='gaze_drift';break
                ready=ready+1 if np.max(abs(goal-b.d.qpos[cam.addr]))<np.deg2rad(5) and all(s['feet']) else 0
                if ready==6:mark('down_ready')
                if i-gaze_start>=300 and (ready<6 or verify):reason='gaze_timeout';break
        mark('request_stop',reason=reason,walks=walks)
        h=stop(b,'baseline');mark('halt',**h)
        if h['result']!='held':return finish('stop_'+h['result'])
        if reason not in ('opening','scanned_opening'):return finish(reason)
        dest=out/'J1';dest.mkdir();r=sequence(dest,cam,b,'J1');mark('J1',result=r)
        if r=='visual_arrival' and after_junction:
            branch=out/'branch';branch.mkdir();r=after_junction(branch,cam,b);mark('branch',result=r)
        return finish(r)
    finally:
        if rig is not None:rig.close()
        cam.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path)
    p.add_argument('--case',choices=['clear','barrier','hidden','dropout'],default='clear')
    p.add_argument('--wide-ticks',type=int,default=4);p.add_argument('--scan-stride',type=int,default=0);p.add_argument('--recheck',action='store_true')
    p.add_argument('--resume-lower-mm',type=int,choices=[0,10],default=10);a=p.parse_args()
    run(a.out,a.case,a.wide_ticks,scan_stride=a.scan_stride,recheck=a.recheck,resume_lower_mm=a.resume_lower_mm)

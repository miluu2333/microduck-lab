"""Re-run the local evidence, no sockets or hardware. Use python -B evaluate.py."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB.parent))

import duck_env
import cv2
import numpy as np

from mapping import Mapper, FORMS
from arena import BOUNDS, clearance, tof100
from plant import FastPlant, DT


def drive(form, goal=None, dt=.20, steps=600, dynamics=False):
    """Ideal kinematics or the same rate-limited FastPlant as the desktop UI."""
    x=y=yaw=travel=0.
    plant=FastPlant(form) if dynamics else None
    substeps=round(dt/DT) if dynamics else 5
    assert not dynamics or (substeps and abs(substeps*DT-dt)<1.e-6)
    contacts=0
    m=Mapper()
    path=[]
    margin=float('inf')
    states=Counter()
    vx_limit=FORMS[form][1]
    radius=FORMS[form][0]
    initial_sweep=None
    coverage_series=[]
    for k in range(steps):
        d=tof100(x, y, yaw)
        m.update(d,x,y,yaw)
        cmd=m.plan(x,y,yaw,form,goal)
        status=cmd['reason']
        states[status]+=1
        vx,wz=cmd['vx'],cmd['wz']
        assert 0 <= vx <= vx_limit and cmd['vy']==0. and abs(wz)<=.55
        if initial_sweep is None and status!='原地扫描':
            initial_sweep=round(k*dt,3)
        if k%10==0:
            coverage_series.append([round(k*dt,3),round(np.count_nonzero(m.odds)/m.odds.size,4)])
        path.append([x,y])
        if status in ('已到达','可达前沿已探索','目标暂不可达','当前净空不足'):
            break
        # Check between control ticks as well as at the observation points.
        for _ in range(substeps):
            h=dt/substeps
            if dynamics:
                plant.step(vx,0.,wz)
                x,y,yaw=plant.x,plant.y,plant.yaw
                contacts+=int(plant.contact)
                travel+=plant.vx*h
            else:
                x+=vx*h*math.cos(yaw+wz*h/2)
                y+=vx*h*math.sin(yaw+wz*h/2)
                yaw=math.atan2(math.sin(yaw+wz*h),math.cos(yaw+wz*h))
                travel+=vx*h
            margin=min(margin,clearance(x,y)-radius)
    else:
        status="超时"
    if math.isinf(margin):
        margin=clearance(x,y)-radius
    xmin,ymin,xmax,ymax=BOUNDS
    low,left=m.cell(xmin+1.e-6,ymin+1.e-6)
    high,right=m.cell(xmax-1.e-6,ymax-1.e-6)
    room=m.odds[low:high+1,left:right+1]
    result=dict(form=form,model="FastPlant" if dynamics else "ideal",contacts=contacts if dynamics else None,
                status=status,goal=goal,dt_s=dt,frames=m.frames,
                initial_scan_s=initial_sweep, travel_m=round(travel,4),
                final_xy_m=[round(x,4),round(y,4)],
                min_margin_m=round(margin,4), states=dict(states),
                goal_error_m=None if not goal else round(math.dist(goal,(x,y)),4),
                map_known_fraction=round(np.mean(m.odds!=0).item(),4),
                room_known_fraction=round(np.mean(room!=0).item(),4),
                coverage_series=coverage_series)
    return result,(m,np.asarray(path))


def replay(filename):
    """Consume the existing duckvis arrays, including their recorded intrinsics."""
    with np.load(filename,allow_pickle=False) as a:
        poses=a['gt_pose']
        depth=a['depth']
        intr=a['intr_depth'][:4]
    assert depth.dtype==np.uint16 and depth.shape[1:]==(100,100)
    assert len(poses)==len(depth)
    # This replay covers x=1..5 m. Use the previous project's room bounds.
    m=Mapper(bounds=(-1.,-3.,7.,3.),intrinsics=intr)
    for d,p in zip(depth,poses):
        fx,fy,fz=p[:3,2]
        yaw=math.atan2(fy,fx)
        pitch=math.atan2(fz,math.hypot(fx,fy))
        m.update(d,*p[:2,3],yaw,tilt=pitch)
    assert m.frames>0 and np.any(m.odds>0) and np.any(m.odds<0)
    result=dict(source=str(filename.relative_to(duck_env.DEEP)).replace(chr(92),'/'),
                kind='synthetic_depth_with_ground_truth_camera_pose',
                frames=len(depth),used_frames=m.frames,
                missing=int(np.count_nonzero((depth==0)|(depth==65535))),
                above_2_5m=int(np.count_nonzero((depth>2500)&(depth<65535))),
                occupied=int(np.count_nonzero(m.odds>0)),free=int(np.count_nonzero(m.odds<0)))
    return result,(m,poses[:,:2,3])


def draw(state, name):
    """Diagnostic rendering only. No map file is read by the controller."""
    m,trace=state
    grid=m.snapshot()['grid']
    codes=np.array([[int(ch) for ch in r] for r in grid])
    colors=np.array([[39,35,31],[223,234,233],[83,94,241],[89,117,138]],np.uint8)
    scale=5
    image=cv2.resize(colors[codes[::-1]],(m.w*scale,m.h*scale),interpolation=cv2.INTER_NEAREST)
    xy=np.asarray([((x-m.x0)*scale/m.res,(m.h-(y-m.y0)/m.res)*scale) for x,y in trace],np.int32)
    cv2.polylines(image,[xy],False,(179,101,5),3,cv2.LINE_AA)
    cv2.circle(image,tuple(xy[0]),7,(33,158,48),-1,cv2.LINE_AA)
    cv2.circle(image,tuple(xy[-1]),7,(203,70,146),-1,cv2.LINE_AA)
    (LAB/name).write_bytes(cv2.imencode('.png',image)[1].tobytes())


def main():
    report={"experiment":"synthetic_closed_loop_depth_feedback","runs":[],"replays":[],"videos":[]}
    for dynamics,dt in ((True,.2),(True,.1),(False,.2)):
        for form in FORMS:
            for goal in (None,(0.,1.80)):
                result,state=drive(form,goal,dt,round(120/dt),dynamics)
                print(result["model"],dt,form,goal,result["status"],result["travel_m"],result["min_margin_m"],flush=True)
                report["runs"].append(result)
                if dynamics and dt==.2:
                    draw(state,form+('_goal.png' if goal else '_explore.png'))
    out=duck_env.DEEP/'out'
    for name in ('rec_syn.npz','accept/rec.npz','accept_ci/rec.npz'):
        result,state=replay(out/name)
        print(result)
        report['replays'].append(result)
        if name=='rec_syn.npz':
            draw(state,'replay.png')
    for movie in sorted(out.rglob('*.mp4')):
        cap=cv2.VideoCapture(str(movie))
        count=0
        while True:
            ok,im=cap.read()
            if not ok:
                break
            count+=1
        cap.release()
        report['videos'].append(dict(source=movie.relative_to(out).as_posix(),decoded=count,
                                     metric_depth_available=False))
    (LAB/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',
                                    encoding='utf-8')
    assert all(r['min_margin_m']>0 and not r['contacts']
               and r['status'] in ('已到达','可达前沿已探索') for r in report['runs'])


if __name__=='__main__':
    main()


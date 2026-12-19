"""Forensics from sealed sensor seeds and saved tracks; no commands are sent."""
from holdout2 import HERE
from validate_robust import verify
from control import np,projection,Plan,Predict,HORIZON
from precision_stop import Frame,tangent,clip,wrap
import arena
import math,json,csv
from collections import deque


def diagnostic(path,sealed):
    d=json.loads(path.read_text(encoding='utf8'))
    with np.load(path.with_suffix('.npz')) as z:
        tr=z['trace']
        tx=z['send_apply_tick']
    c=d['conditions']
    seed=c['seed']
    g=np.random.default_rng(seed)
    vel=np.random.default_rng(seed+18013)
    p=Plan(**sealed['plan'][d['form']])
    estimator=Predict(d['form'],np.zeros(14),p)
    window=deque(maxlen=estimator.window.maxlen)
    peak=abs(tr[:,4]).argmax()
    start=max(0,peak-1400)
    last=min(peak+1401,len(tr)-1)
    # At a 200 Hz step the controller reads the state before the next mj_step.
    # The synthetic frame's pitch rate is not in the trajectory; it only enters
    # sagittal ankle stabilization, not any lateral field reconstructed below.
    rows=[]
    for i in range(last):
        t,x,y,z,e,roll,pitch,yaw,vx,vy,_=tr[i]
        dx,dy,dpsi=g.standard_normal(3)
        dvx,dvy=vel.standard_normal(2)
        frame=Frame(t,x+.001*(c['bias_mm'][0]+c['noise_mm']*dx),
                   y+.001*(c['bias_mm'][1]+c['noise_mm']*dy),
                   yaw+math.radians(c['yaw_bias_deg']+c['yaw_noise_deg']*dpsi),
                   vx+.001*c['speed_noise_mm_s']*dvx,vy+.001*c['speed_noise_mm_s']*dvy,
                   pitch,0.,min(i,c['delay_steps']))
        if not i:queue=deque(maxlen=c['delay_steps']+1)
        queue.append(frame)
        capture=queue[0]
        frame=frame._replace(x=capture.x,y=capture.y,yaw=capture.yaw)
        est=estimator.observe(frame)
        fx=est.x+HORIZON*p.lead*est.vx
        fy=est.y+HORIZON*p.lead*est.vy
        u,a=projection(fx,fy)
        err=float(arena.track_error(fx,fy))
        v=est.vx*math.cos(a)+est.vy*math.sin(a)
        de=est.vx*math.sin(a)-est.vy*math.cos(a)
        window.append((err,wrap(a-est.yaw),v))
        if i<start:continue
        es,he,meanv=(sum(x)/len(window) for x in zip(*window))
        meanv=clip(meanv,.13)
        rate=wrap(tangent(u+.37*meanv)-tangent(u-.07*meanv))/.44
        if d['form']=='walk':
            turn=.28*(he+es*10)+rate*.12
            sat=abs(28*es)>=.075
            lateral=clip(-p.hip*(err+.012*de),.02)
        else:
            turn=1.5*(he+es*50)+rate*1.2
            sat=abs(turn)>=.09
            lateral=clip(-10*err-.15*de,.10)
        real_arc,a_real=projection(x,y)
        rows.append(dict(t=t,s=real_arc,e=e,heading=wrap(a_real-yaw),roll=roll,pitch=pitch,
                         avg_e=es*1000,heading_filtered=he,est_error=1000*err-e,
                         turn=turn,sat=float(sat),lateral=lateral,
                         pred_error=1000*math.hypot(fx-x,fy-y)))
    arr=lambda k:np.array([r[k] for r in rows])
    before=(arr('t')>=tr[peak,0]-1.)&(arr('t')<=tr[peak,0])
    area=tx[(tx[:,0]>=start)&(tx[:,0]<last)]
    near=rows[peak-start]
    stats=dict(key=d['key'],peak_s=d['peak_time_s'],peak_mm=d['max_mm'],post5_mm=d.get('post5_mm'),
               exceed=d['exceed_samples'],peak_arc=near['s'],peak_signed_mm=near['e'],
               signed_roll_deg=math.degrees(near['roll']),heading_error_deg=math.degrees(near['heading']),
               peak_est_error_mm=near['est_error'],mean1s_e=arr('e')[before].mean(),
               mean1s_abs_est_error=np.abs(arr('est_error')[before]).mean(),
               peak_abs_pred_error14s=arr('pred_error').max(),mean1s_turn=arr('turn')[before].mean(),
               saturation1s=arr('sat')[before].mean(),peak_abs_roll_deg1s=math.degrees(np.abs(arr('roll')[before]).max()),
               max_interarrival_ms=int(5*np.diff(area[:,1]).max()))
    if not d['passes_5ms']:
        folder=HERE/'diagnostic'
        folder.mkdir(exist_ok=True)
        with (folder/(d['key']+'.csv')).open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        print(d['key'],{k:round(v,3) for k,v in stats.items() if k not in ('key','exceed')})
    return stats


if __name__=='__main__':
    import sys
    sealed=verify()
    out=[]
    for path in sorted((HERE.parent/'validation').glob('*.json')):
        if '--all' in sys.argv or not json.loads(path.read_text())['passes_5ms']:
            out.append(diagnostic(path,sealed))
    with (HERE/'diagnostics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)

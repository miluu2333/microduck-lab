"""Recorder only. Ground truth and pass/fail calculations are unavailable to LocalDock."""
from contextlib import contextmanager
import math
import mujoco as mj
import numpy as np

def require(value,reason):
    if not value:
        raise ValueError(reason)

@contextmanager
def record_steps(plant,frames):
    """Tap each real mj_step. Ignore all cloned predictor rollouts."""
    m,d=plant.m,plant.d
    require(abs(float(m.opt.timestep)-.005)<1e-15,'expected 5 ms physics')
    root=int(m.body_jntadr[plant.base])
    require(root>=0 and m.jnt_type[root]==mj.mjtJoint.mjJNT_FREE and m.jnt_qposadr[root]==0
            and m.jnt_dofadr[root]==0,'need trunk free joint at index 0')
    rotation=np.zeros(9)
    def capture():
        # Avoid mj_forward and avoid all assignments to physical model data.
        mj.mju_quat2Mat(rotation,d.qpos[3:7])
        yaw=math.atan2(rotation[3],rotation[0])
        x,y,z=map(float,d.qpos[:3])
        vx,vy=map(float,d.qvel[:2])
        frames.append(dict(index=len(frames),time_s=float(d.time),x_m=x,y_m=y,yaw_rad=yaw,
                 z_m=z,up_z=float(rotation[8]),world_vx_mm_s=1000*vx,world_vy_mm_s=1000*vy,
                 forward_mm_s=1000*(vx*math.cos(yaw)+vy*math.sin(yaw)),
                 speed_mm_s=1000*math.hypot(vx,vy),
                 fallen=int(z<.075 or rotation[8]<.5),
                 virtual_contact=int(plant._clearance(x,y)<(.20 if plant.form=='roll' else .16)),
                 warning=int(any(d.warning.number))))
    class Recorder:
        def __getattr__(self,k):
            return getattr(mj,k)
        def mj_step(self,model,data):
            mj.mj_step(model,data)
            if data is d:
                require(model is m,'unexpected live model')
                capture()
    scope=plant.step.__func__.__globals__
    prev=scope['mj']
    require(prev is mj,'unexpected MuJoCo binding')
    capture()
    scope['mj']=Recorder()
    try:
        yield
    finally:
        scope['mj']=prev

def compare_prefix(record,actual,rows,warning):
    """After the controller stops, compare the recorded mission and actual prefix."""
    delta=0.
    for phase,t,x,y,yaw in record['states']:
        s=rows[round(t/.02)]
        delta=max(delta,*(abs(s[k]-expected) for k,expected in zip(('t','x','y','yaw'),(t,x,y,yaw))))
    delta=max(delta,*(abs(actual[k]-record['end'][k]) for k in ('t','x','y','yaw')))
    return dict(prefix_stages=[stage[0] for stage in record['states']],prefix_max_abs_diff=delta,
                prefix_ticks=len(rows)-1,holds=len(record['commands'])+1-len(rows),
                prefix_valid=bool(delta<1e-8 and not warning and
                    not any(s['contact'] or s['fallen'] for s in rows)))

def assess(origin,frames,trace,prefix,ending):
    """Score only after control has terminated. Keep every step, including failures."""
    require(len(frames)==4*len(trace)+1,'physics/control count mismatch')
    first=frames[0]
    errors=[]
    yaw_errors=[]
    speed_errors=[]
    for i,f in enumerate(frames):
        require(abs(f['time_s']-first['time_s']-.005*i)<1e-8,'missing physics step')
        require(all(math.isfinite(v) for v in f.values()),'invalid state')
        f['err_mm']=1000*math.hypot(f['x_m']-origin[0],f['y_m']-origin[1])
        if i%4==0 and i>0:
            p=trace[i//4-1]
            errors.append(abs(f['time_s']-p['time_s']))
            yaw_errors.append(abs(f['yaw_rad']-p['yaw_rad']))
            speed_errors.append(abs(f['forward_mm_s']-p['forward_mm_s']))
    require(max(errors,default=0.)<1e-8,'observed times mismatch')
    require(max(yaw_errors,default=0.)<math.radians(.0500001),'heading mismatch')
    require(max(speed_errors,default=0.)<.0500001,'velocity mismatch')
    valid=(len(frames)>=801 and ending['zero_ticks']==200
           and all(r['phase']=='validate' for r in trace[-200:]))
    unsafe=sum(bool(f['fallen'] or f['warning'] or f['virtual_contact']) for f in frames)
    result=dict(physical_frames=len(frames),idle_mm=first['err_mm'],clock_max_diff=max(errors,default=0.),
                terminal_unsafe_frames=unsafe,window_complete=valid,truth_pass=False,demonstrated=False)
    for f in frames:
        f['window']=int(valid and f['index']>=len(frames)-801)
        f['relative_s']=''
        f['distance_from_stop_mm']=''
    if not valid:
        return result
    samples=frames[-801:]
    mid=samples[400]
    last=samples[-1]
    for index,s in enumerate(samples):
        s['relative_s']=(index-400)*.005
        s['distance_from_stop_mm']=1000*math.hypot(s['x_m']-mid['x_m'],s['y_m']-mid['y_m'])
    peak=max(samples,key=lambda s:s['err_mm'])
    count=sum(s['err_mm']>5 for s in samples)
    result.update(window_samples=len(samples),over_limit=count,max_mm=peak['err_mm'],
              max_before_mm=max(s['err_mm'] for s in samples[:401]),
              max_after_mm=max(s['err_mm'] for s in samples[400:]),
              peak_relative_s=peak['relative_s'],stop_s=mid['time_s'],stop_mm=mid['err_mm'],
              plus2_mm=last['err_mm'],max_relative_to_stop_mm=max(s['distance_from_stop_mm'] for s in samples[400:]),
              plus2_yaw_rad=last['yaw_rad'],max_speed_mm_s=max(s['speed_mm_s'] for s in samples),
              final_forward_mm_s=last['forward_mm_s'],final_speed_mm_s=last['speed_mm_s'],
              truth_pass=bool(prefix['prefix_valid'] and count==0 and unsafe==0 and abs(last['forward_mm_s'])<5.))
    result['demonstrated']=bool(ending['accepted'] and result['truth_pass'])
    return result


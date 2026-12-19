"""Read-only integration probe for ft. Run sequentially inside each process."""
from pathlib import Path
import argparse,math,sys,json,time
ROOT=Path("D:/资料/MicroDuck/15_双形态具身控制")
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import duck_env,arena,plant
import numpy as np

R,H,L=arena.RADIUS,arena.HALF,arena.LAP_LENGTH
def wrap(x):
    return math.atan2(math.sin(x),math.cos(x))

def projection(x,y):
    if x>H:
        a=math.atan2(x-H,R-y)
        return H+R*a,a
    if x < -H:
        a=math.atan2(x+H,R-y)+math.tau
        return 3*H+R*a,a
    if y>R:
        return 2*H+math.pi*R-x,math.pi
    return x,0.

def tangent(s):
    s=(s+H)%L-H
    if s<H:return 0.
    if s<H+math.pi*R:return (s-H)/R
    if s<3*H+math.pi*R:return math.pi
    return (s-3*H)/R

class Monitor:
    def __init__(self,bot):
        self.context=type(bot).step.__globals__
        self.original=self.context['mj']
        self.bot=bot
        self.rows=[]
        self.read(bot.d)

    def read(self,d):
        self.rows.append((d.time,float(d.qpos[0]),float(d.qpos[1]),float(d.qpos[2])))
    def __getattr__(self,key):
        return getattr(self.original,key)
    def __enter__(self):
        self.context['mj']=self
        return self
    def __exit__(self,*args):
        self.context['mj']=self.original
    def mj_step(self,m,d):
        self.original.mj_step(m,d)
        assert d is self.bot.d
        self.read(d)

def run(bot,policy=None,*,pilot=None,cap=130,tag=None):
    camera=pilot is not None
    assert camera != (policy is not None)
    s=bot.state()
    assert (s['t'],s['x'],s['y'],s['yaw'])==(0.,0.,0.,0.)
    turns=progress=u0=0.
    success=False
    ops=[]
    t0=time.monotonic()
    if camera:
        pilot.command(dict(client='precision_lab',seq=1,stamp=0.,op='start',mode='line',epoch=pilot.epoch),now=0.)
    with Monitor(bot) as obs:
        for i in range(round(cap/.02)):
            prev=s
            if camera:
                now=i*.02
                if i%10==9:
                    pilot.command(dict(client='precision_lab',seq=i+2,stamp=now,op='keep',epoch=pilot.epoch),now=now)
                pilot.tick(now)
                if pilot.mode=='idle' and pilot.steps==i:break
                v,w,pan,tilt=pilot.v,pilot.w,pilot.pan,pilot.tilt
                s=bot.state()
            else:
                v,w,pan,tilt=policy(s)
                assert abs(w)<=.55+1e-12 and ((-.15<=v<=.25) if bot.form=='roll' else (0<=v<=.23))
                s=bot.step(v,0.,w,pan,tilt)
            u,a=projection(s['x'],s['y'])
            progress+=(u-u0+L/2)%L-L/2
            u0=u
            turns+=wrap(s['yaw']-prev['yaw'])
            ops.append([v,w,pan,tilt,s['yaw'],s['vx'],s['drive'],s['turn'],progress])
            if s['fallen'] or s['contact'] or s['rejected']:break
            if (turns>math.tau-.48 and prev['x']<0<=s['x'] and abs(s['y'])<.25 and progress>=L-1e-10):
                success=True
                if camera:assert pilot.laps==1
                break
            if camera and pilot.mode=='idle':break
    path=np.array(obs.rows)
    dt=float(bot.m.opt.timestep)
    assert len(path)==1+4*len(ops)
    np.testing.assert_allclose(np.diff(path[:,0]),dt,atol=1e-10,rtol=0)
    e=arena.track_error(*path[:,1:3].T)*1e3
    assert np.isfinite(e).all()
    k=np.argmax(abs(e))
    bad=np.flatnonzero(abs(e)>5.)
    metrics=dict(form=bot.form,tag=tag,sensor='Pilot RGB' if camera else 'simulator pose',complete=success,
        steps=len(ops),samples=len(path),physics_hz=1/dt,last_progress_m=progress,lap_length_m=L,
        progress_percent=100*progress/L,seconds=s['t'],max_mm=float(abs(e[k])),peak_time_s=float(path[k,0]),
        rms_mm=float(np.sqrt(np.mean(e*e))),exceed_samples=len(bad),
        first_exceed_s=float(path[bad[0],0]) if len(bad) else None,pass_5mm=success and not len(bad),
        final_pose=[s['x'],s['y'],s['yaw']],winding=turns,contact=s['contact'],fallen=s['fallen'],
        elapsed_wall_s=time.monotonic()-t0)
    if tag:
        stem=HERE/(tag+'_'+bot.form)
        np.savez_compressed(str(stem)+'.npz',txyz=path,error_mm=e,actions=np.array(ops),
            columns=['vx','wz','pan','tilt','yaw_end','vx_end','drive_end','turn_end','s_end'])
        Path(str(stem)+'.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8')
    return metrics,path,e,np.array(ops)

def camera(form):
    from pilot import Pilot
    p=Pilot('ft',form)
    try:print(json.dumps(run(p.robot,pilot=p,tag='camera')[0]),flush=True)
    finally:p.close()

if __name__=='__main__':
    for f in sys.argv[1:] or ['walk','roll']:camera(f)

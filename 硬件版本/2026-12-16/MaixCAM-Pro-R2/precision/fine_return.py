"""Offline terminal docking with a forward-only simulation model. No pose write-back."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import numpy as np

DT=.02
_E=np.eye(14)
_X=_E[2]-_E[4]-_E[11]+_E[13]
_Y=-_E[1]-_E[10]
_K=_E[3]+_E[12]
_A=_E[4]+_E[13]
_R=_E[1]-_E[10]
_D=_E[2]-_E[4]+_E[11]-_E[13]
_OFFSETS={
    'tripod': _K+_Y, 'shift': _K-_Y, 'push': _A+_Y,
    'roll': _R,'split': _K+_R,'stride':_D,'axis':_X,
    'knee': _K, 'yaw':_E[0]-_E[9], 'hip':_E[2]+_E[11],
    'tuck':_K+_A, 'foot':_E[4]-_E[13],
}


@dataclass(frozen=True)
class Pulse:
    n:int
    vx:float=0.
    wz:float=0.
    kind:str=''
    gain:float=0.
    rest:int=38


def advance(b,p,i):
    """One 20 ms tick. BAM consumes joint targets on the following tick."""
    active=i<p.n
    s=b.step(p.vx if active else 0.,0.,p.wz if active else 0.)
    if p.kind and active:
        off=_OFFSETS[p.kind]*p.gain*min(1.,(i+1)/2,(p.n-i)/2)
        mask=off!=0.
        lo,hi=b.m.jnt_range[b.m.actuator_trnid[:,0]].T
        target=b.bam.q_target
        target[mask]=np.clip((target+off)[mask],lo[mask],hi[mask])
    return s


def _forecast(bot,model):
    """Clone a predictor ONLY. Never assign a predicted state back to the plant."""
    clone=copy.copy(bot)
    clone.m=model
    clone.d=copy.copy(bot.d)
    clone.obs,clone.last=bot.obs.copy(),bot.last.copy()
    clone.bam=copy.deepcopy(bot.bam,{id(bot.m):model,id(bot.d):clone.d})
    clone._renderer=None
    model.dof_frictionloss[:]=bot.m.dof_frictionloss
    model.dof_damping[:]=bot.m.dof_damping
    return clone


def _residual(s,origin):
    dx=origin[0]-s['x']
    dy=origin[1]-s['y']
    c,sn=math.cos(s['yaw']),math.sin(s['yaw'])
    return c*dx+sn*dy,-sn*dx+c*dy


def distance(s,origin):
    return math.hypot(origin[0]-s['x'],origin[1]-s['y'])


def _options(form,x,y,seed,level):
    left=1 if y>=0 else -1
    front=1 if x>=0 else -1
    roll=form=='roll'
    if abs(x)>.005 and (x>0 or roll):
        if roll:
            speed=.19 if front>0 else -.108
            expected=int(23+abs(x)*(400 if x>0 else 290))
            bound=(16,90)
        else:
            speed=.16
            expected=int(abs(x)*315+2)
            bound=(4,46)
        turn=max(-.55,min(.55,1.7*math.atan2(y,abs(x))))
        for offset,wz in ((0,turn),(0,0),(-4,turn),(4,turn),(0,.48*left),(-2,-.35*left),
                          (-7,0),(7,0),(-10,.52*left),(8,-.48*left)):
            n=min(bound[1],max(bound[0],expected+offset))
            yield Pulse(n,speed,wz,rest=50 if roll else 38)
    if abs(y)>.005 or level:
        for n in [20,38,60]:
            yield Pulse(n,0.,left*.55,rest=42)
            yield Pulse(n,0.,-left*.55,rest=42)
    for name,gain,n in [('tripod',left*.23,10),('shift',left*.25,12),('push',left*.27,12),
                        ('split',left*.21,14),('roll',left*.27,12),('knee',left*.27,9),
                        ('yaw',-left*.25,10),('tuck',left*.245,10),('hip',left*.24,10),
                        ('stride',left*.20,9),('axis',front*.19,7),('foot',-front*.205,9),
                        ('stride',-left*.23,10),('split',.25,12)]:
        yield Pulse(n,kind=name,gain=gain)
    rng=np.random.default_rng(seed)
    for _ in range(18+level*12):
        kind=rng.choice(list(_OFFSETS))
        gain=float(rng.uniform(.18,.31))*rng.choice([-1,1])
        yield Pulse(int(rng.integers(5,18)),kind=str(kind),gain=float(gain))


def choose(b,pm,origin,seed,level=0,abort=None):
    s=b.state()
    x,y=_residual(s,origin)
    d=math.hypot(x,y)
    best=math.inf
    choice=None
    seen=set()
    for p in _options(b.form,x,y,seed,level):
        if abort is not None and abort.is_set():return None,math.inf,len(seen)
        if p in seen:continue
        seen.add(p)
        if p.kind and best<.44*d and d>.016:break
        c=_forecast(b,pm)
        history=[]
        for i in range(p.n+p.rest):
            z=advance(c,p,i)
            if z['fallen'] or z['contact'] or c.d.xmat[c.base,8]<.88:break
            history.append(distance(z,origin))
        else:
            if abs(z['vx'])>.055:continue
            tail=max(history[-6:])
            peak=max(history)
            score=.60*history[-1]+.40*tail+.07*max(0.,peak-d-.015)
            if score < best:
                best=score
                choice=p
            if best<.00235 or best<.28*d and d>.030:
                break
    return choice,best,len(seen)


class FineReturn:
    """Call step() once per physics tick. No external physics stepping in this phase."""
    def __init__(self,robot,origin=(0.,0.),*,seed=101,noise_mm=0.,bias_mm=(0.,0.),max_rounds=18,background=False):
        self.bot=robot
        self.origin=tuple(map(float,origin))
        if not hasattr(robot,'bam') or robot.form not in ('walk','roll'):
            raise TypeError('Requires the MuJoCo physical plant')
        if len(self.origin)!=2 or not all(map(math.isfinite,self.origin)):
            raise ValueError('Origin must be a finite XY pair in metres')
        self.model=copy.copy(robot.m)
        self._pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='docking') if background else None
        self._snapshot_model=copy.copy(robot.m) if background else None
        self._job=None
        self._abort=Event()
        self.seed=seed
        self.noise=float(noise_mm)*.001
        self.bias=np.asarray(bias_mm,dtype=float)*.001
        if self.bias.shape!=(2,) or not np.isfinite(self.bias).all() or not 0<=self.noise<math.inf:
            raise ValueError('Invalid localization noise')
        self.rng=np.random.default_rng(seed)
        self.done=False
        self.success=False
        self.reason=''
        self.trace=[]
        self.plans=[]
        self.remaining=0
        self.level=0
        self.max_rounds=max_rounds
        self.phase='search'
        self.still=0
        self.stop_mm=self.after_mm=self.max_mm=None

    @property
    def planning(self):
        return self._job is not None

    def close(self):
        self._abort.set()
        if self._pool is not None:
            self._pool.shutdown(wait=False,cancel_futures=True)
            self._pool=None
        if not self.done:self.stop('cancelled')

    def estimate(self):
        return np.asarray(self.origin)-self.bias-self.rng.normal(0,self.noise,2)

    def stop(self,reason,success=False):
        self.reason=reason
        self.success=success
        self.done=True

    def _plan(self,s):
        if self._job is not None:
            if not self._job.done():return
            job,self._job=self._job,None
            if abs(s['t']-self._issued_t)>1e-9:
                self.stop('stale_forecast')
                return
            self._accept(*job.result(),self._issued_d,self._started)
            return
        goal=self.estimate()
        d=distance(s,goal)
        if d<.0034:
            self.phase='validate'
            self.still=0
            return
        if len(self.plans)>=self.max_rounds or d>.18 or self.level>=4:
            self.stop('precision_not_reached')
            return
        self._started=time.perf_counter()
        args=(self.model,goal,self.seed+len(self.plans),self.level,self._abort)
        if self._pool is not None:
            # The worker holds only a private snapshot, never the live plant or GL context.
            self._issued_t=s['t']
            self._issued_d=d
            snapshot=_forecast(self.bot,self._snapshot_model)
            self._job=self._pool.submit(choose,snapshot,*args)
            return
        self._accept(*choose(self.bot,*args),d,self._started)

    def _accept(self,p,score,count,d,started):
        if p is None:
            self.stop('no_safe_pulse')
            return
        self.level=self.level+1 if score>d-.0005 else 0
        self.pulse=p
        self.remaining=p.n+p.rest
        self.plans.append(dict(pulse=p.__dict__,n=count,before_mm=1000*d,
                               expected_mm=1000*score,wall_s=time.perf_counter()-started))

    def step(self):
        s=self.bot.state()
        if self.done:return s
        if s['fallen'] or s['contact']:
            self.stop('fallen' if s['fallen'] else 'clearance')
            return s
        if self.phase=='search' and self.remaining==0:
            self._plan(s)
        if self.done or self.planning:return s
        if self.phase=='search':
            k=self.pulse.n+self.pulse.rest-self.remaining
            s=advance(self.bot,self.pulse,k)
            self.remaining-=1
        else:
            s=self.bot.step(0,0,0)
            self.still+=1
            if self.still%10==0 and distance(s,self.estimate())>.0044:
                self.phase='search'
                self.stop_mm=None
            elif self.still==100:
                self.stop_mm=1000*distance(s,self.origin)
            elif self.still>=200:
                self.after_mm=1000*distance(s,self.origin)
                self.max_mm=max([self.after_mm]+[r[5] for r in self.trace[-200:]])
                good=self.max_mm<=5. and abs(s['vx'])<.005
                self.stop('settled' if good else 'truth_outside_tolerance',good)
        self.trace.append((s['t'],s['x'],s['y'],s['yaw'],s['vx'],distance(s,self.origin)*1000,self.phase))
        if s['fallen'] or s['contact']:
            self.stop('fallen' if s['fallen'] else 'clearance')
        if len(self.trace)>2400:
            self.stop('timeout')
        return s

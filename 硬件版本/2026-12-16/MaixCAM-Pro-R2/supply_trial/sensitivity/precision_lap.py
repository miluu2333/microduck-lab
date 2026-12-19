"""Offline 200 Hz reference generator for the original FT/BAM simulator only.

One .step() advances four physical timesteps. No device, network, hidden pose
resets, direct torques or solver overrides. Position truth is the default input.
"""
from __future__ import annotations

from collections import deque
import math
import arena
import mujoco as mj
import numpy as np

BENCH_VIN = 6.0
R,H,L=arena.RADIUS,arena.HALF,arena.LAP_LENGTH


def wrap(x):
    return math.atan2(math.sin(x), math.cos(x))


def clip(x, bound):
    return min(bound, max(-bound, x))


def projection(x,y):
    """Nearest centreline arc coordinate and unit tangent direction."""
    if x > H:
        a=math.atan2(x-H,R-y)
        return H+R*a,a
    if x < -H:
        a=math.atan2(x+H,R-y)+math.tau
        return 3*H+R*a,a
    if y > R:
        return 2*H+math.pi*R-x, math.pi
    return x,0.


def tangent(s):
    s=(s+H)%L-H
    if s < H:return 0.
    if s < H+math.pi*R:return (s-H)/R
    if s < 3*H+math.pi*R:return math.pi
    return (s-3*H)/R


def euler(d):
    w,x,y,z=d.qpos[3:7]
    yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    roll=math.atan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch=math.asin(clip(2*(w*y-z*x),1.))
    return roll,pitch,yaw


class PrecisionLap:
    """Call only on a fresh plant.make_plant("ft", form) at the stock start.

    complete signals the original directional crossing. By default continue
    until done to collect an additional stop and four-second stability check.
    Set settle=False to take over at speed at complete, with no automatic hold.
    """
    columns=('t_s','x_m','y_m','z_m','error_mm','roll_rad','pitch_rad',
             'yaw_rad','vx_world','vy_world','distance_home_mm')

    def __init__(self,bot,*,settle=True,noise_mm=0.,yaw_noise_deg=0.,delay_steps=0,
                 seed=812,record_actions=False):
        if not hasattr(bot,'bam') or bot.form not in ('walk','roll'):
            raise TypeError('FT MuJoCo/BAM simulator required')
        if bot.m.opt.timestep != .005 or bot.m.nu != 14 or not np.isclose(bot.vin,BENCH_VIN,atol=1e-10,rtol=0):
            raise ValueError('Expected 200 Hz, 14-axis model at the declared comparison voltage')
        s=bot.state()
        if any(s[k]!=0. for k in ('t','x','y','yaw')) or s['fallen']:
            raise ValueError('Requires a fresh model at the original start')
        if type(delay_steps)!=int or not 0<=delay_steps<=100:
            raise ValueError('Invalid pose latency in physical steps')
        if not (0.<=noise_mm<=10. and 0.<=yaw_noise_deg<=5.):
            raise ValueError('Invalid localization experiment')
        self.bot=bot
        self.walk=bot.form=='walk'
        self.settle=settle
        self.hz,self.amp,self.lift,self.phase=(5.6,.155,.175,-1.1) if self.walk else (5.5,.2,.25,-.92)
        self.window=deque(maxlen=round(200/self.hz))
        self.delay=deque(maxlen=delay_steps+1)
        self.rng=np.random.default_rng(seed)
        self.noise_mm=noise_mm
        self.yaw_noise_deg=yaw_noise_deg
        self.lo,self.hi=bot.m.jnt_range[bot.m.actuator_trnid[:,0]].T
        self.trace=[]
        self.actions=[] if record_actions else None
        self.complete=self.done=self.success=False
        self.reason='following'
        self.lap_seconds=self.lap_peak_mm=self.lap_rms_mm=None
        self.lap_samples=0
        self.max_mm=self.seconds=self.progress_m=self.winding=0.
        self.exceed_samples=0
        self._sum_sq=self._arc=0.
        self._record()

    @property
    def rms_mm(self):
        return math.sqrt(self._sum_sq/len(self.trace))

    def _record(self):
        d=self.bot.d
        x,y,z=map(float,d.qpos[:3])
        err=1000*float(arena.track_error(x,y))
        self.seconds=float(d.time)
        self.trace.append((self.seconds,x,y,z,err,*euler(d),float(d.qvel[0]),
                           float(d.qvel[1]),1000*math.hypot(x,y)))
        self.max_mm=max(self.max_mm,abs(err))
        self.exceed_samples+=int(abs(err)>5.)
        self._sum_sq+=err*err

    def _action(self):
        b,d=self.bot,self.bot.d
        x,y=d.qpos[:2]
        _,pitch,yaw=self.trace[-1][5:8]
        if self.noise_mm or self.yaw_noise_deg:
            a,bias,c=self.rng.standard_normal(3)
            x+=a*self.noise_mm*.001
            y+=bias*self.noise_mm*.001
            yaw+=math.radians(c*self.yaw_noise_deg)
        self.delay.append((x,y,yaw))
        x,y,yaw=self.delay[0]
        u,a=projection(x,y)
        e=float(arena.track_error(x,y))
        vx=d.qvel[0]*math.cos(a)+d.qvel[1]*math.sin(a)
        de=d.qvel[0]*math.sin(a)-d.qvel[1]*math.cos(a)
        self.window.append((e,wrap(a-yaw),vx))
        n=len(self.window)
        es,he,v=(sum(c)/n for c in zip(*self.window))
        v=clip(v,.13)
        rate=wrap(tangent(u+v*(.15+.22))-tangent(u+v*(.15-.22)))/.44
        if self.walk:
            flat=clip(.28*(he+es*10)+rate*.12,.09)
            bias=0.
            approach=clip(28*es,.075)
            exit_rate=clip(-28*es,.075)
            delta=0.
        else:
            flat=approach=exit_rate=0.
            bias=clip(1.5*(he+es*50)+rate*1.2,.09)
            delta=clip(-10.*e-.15*de,.1)

        t=d.time
        elapsed=max(0.,t-.15)
        scale=min(1.,elapsed/.4)
        if self.complete:
            scale=max(0.,1.-(t-self.lap_seconds)/.12)
            delta*=scale
        w=math.tau*self.hz*elapsed
        si,co=math.sin(w),math.cos(w+self.phase)
        lean=.09*min(1.,t/.3)
        stabilization=clip(1.6*pitch+.06*d.qvel[4],.25)
        out=b.zero.astype(np.float64)
        for j,side in [(0,1.),(9,-1.)]:
            stride=(self.amp*side-bias)*si*scale
            lift=self.lift*max(0.,-co*side)*scale
            out[j+1]+=delta+flat*scale+side*(exit_rate*si+approach*math.cos(w))*scale
            out[j+2]+=side*(stride+lift+lean)
            out[j+3]+=side*2*lift
            out[j+4]+=side*(-stride+lift-lean+stabilization)
        if not np.isfinite(out).all() or np.any(out<self.lo) or np.any(out>self.hi):
            raise FloatingPointError('Joint target invalid or outside the original limits')
        return out

    def step(self):
        b=self.bot
        if self.done:return b.state()
        prev=b.state()
        for _ in range(4):
            target=self._action()
            b.bam.q_target[:]=target
            if self.actions is not None:self.actions.append(target)
            b.bam.update()
            mj.mj_step(b.m,b.d)
            if not np.isfinite(b.d.qpos).all() or np.any(b.d.warning.number):
                raise FloatingPointError('Invalid simulated motion')
            self._record()
        mj.mj_forward(b.m,b.d)
        s=b.state()
        u,_=projection(s['x'],s['y'])
        self.progress_m+=(u-self._arc+L/2)%L-L/2
        self._arc=u
        self.winding+=wrap(s['yaw']-prev['yaw'])
        if b.d.qpos[2]<.075 or b.d.xmat[b.base,8]<.5 or s['contact']:
            self.done=True
            self.reason='fall_or_contact'
            return s
        if not self.complete:
            if (self.winding>math.tau-.48 and prev['x']<0<=s['x'] and
                    abs(s['y'])<.25 and self.progress_m>=L-1e-10):
                self.complete=True
                self.lap_samples=len(self.trace)
                self.lap_seconds=self.seconds
                self.lap_peak_mm,self.lap_rms_mm=self.max_mm,self.rms_mm
                self.reason='stopping' if self.settle else 'crossed'
                if not self.settle:
                    self.done=True
                    self.success=self.max_mm<=5.
            elif self.seconds>=560.:
                self.done=True
                self.reason='timeout'
        elif self.seconds-self.lap_seconds>=4.14-1e-8:
            self.done=True
            self.success=self.max_mm<=5.
            self.reason='stopped' if self.success else 'tracking_limit'
        return s


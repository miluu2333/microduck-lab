"""FT simulation only. Measured-pose steering and stopping; independent truth audit."""
from __future__ import annotations
import math
from collections import deque
from typing import NamedTuple
import numpy as np
import mujoco as mj
import arena
from precision_lap import PrecisionLap as Audit, wrap, clip, projection, tangent, L


class Frame(NamedTuple):
    clock: float
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    pitch: float
    pitch_rate: float
    latency: int


class Perception:
    """Synthetic localization x,y,yaw with fixed bias, Gaussian noise and delay.
    Linear velocities use an independent optional noise source. Pitch/rate are
    idealized IMU observations. Neither braking nor steering sees score fields.
    """
    def __init__(self,seed,noise_mm,yaw_noise_deg,delay_steps,bias_mm,yaw_bias_deg,speed_noise_mm_s):
        self.xy_bias=tuple(float(v)*.001 for v in bias_mm)
        self.yaw_bias=math.radians(yaw_bias_deg)
        self.pos,self.yaw=noise_mm*.001,math.radians(yaw_noise_deg)
        self.vel=speed_noise_mm_s*.001
        self.random=np.random.default_rng(seed)
        self.motion=np.random.default_rng(seed+18013)
        self.queue=deque(maxlen=delay_steps+1)
        if len(self.xy_bias)!=2 or not np.isfinite([*self.xy_bias,self.yaw_bias,self.vel]).all() or self.vel<0:
            raise ValueError('Invalid simulation challenge')

    def read(self,d):
        x,y=d.qpos[:2]
        w,i,j,k=d.qpos[3:7]
        yaw=math.atan2(2*(w*k+i*j),1-2*(j*j+k*k))
        pitch=math.asin(clip(2*(w*j-k*i),1.))
        x+=self.xy_bias[0]
        y+=self.xy_bias[1]
        yaw+=self.yaw_bias
        if self.pos or self.yaw:
            a,b,c=self.random.standard_normal(3)
            x+=a*self.pos
            y+=b*self.pos
            yaw+=c*self.yaw
        self.queue.append((x,y,yaw))
        vx,vy=d.qvel[:2]
        if self.vel:
            a,b=self.motion.standard_normal(2)
            vx+=a*self.vel
            vy+=b*self.vel
        return Frame(d.time,*self.queue[0],vx,vy,pitch,d.qvel[4],len(self.queue)-1)


class MeasuredPolicy:
    """Pure measurement-to-angle function with memory, no robot or score access."""
    def __init__(self,form,zero,profile):
        self.zero=zero.copy()
        self.walk=form=='walk'
        self.profile=profile
        if profile not in ('standard','fast','robust'):
            raise ValueError('Unknown profile')
        self.hz,self.amp,self.lift,self.phase=(5.6,.155,.175,-1.1) if self.walk else (5.5,.2,.25,-.92)
        if profile=='fast' and self.walk:
            self.amp,self.lift,self.phase=.18,.22,-.95
        if profile=='fast' and not self.walk:
            self.amp,self.lift=.22,.27
        self.window=deque(maxlen=round(200/self.hz))
        self.filter=deque(maxlen=64 if profile=="robust" and self.walk else 48)
        self.odom=deque(maxlen=104)
        self.last_u=self.progress=0.
        self.approach_time=self.brake_time=None
        self.slow_factor=.78 if self.walk else .71
        if profile=="robust":self.slow_factor=.73 if self.walk else .68
        self.threshold_mm=-.2 if self.walk else .1
        self.ramp=.12
        self.xhat=None
        self.events=[]

    def _pace(self,f,u):
        # Arc progress uses only delayed position. End of the same complete lap.
        self.progress+=(u-self.last_u+L/2)%L-L/2
        self.last_u=u
        t=f.clock
        scale=min(1.,max(0.,t-.15)/.4)
        if self.progress<L-.16 and self.approach_time is None:
            return scale,1.
        # Predict the current position of each delayed sample through a short
        # window of measured velocities. No long-distance odometry integration.
        p=(self.odom[-1] if self.odom else 0.)+.005*f.vx
        self.odom.append(p)
        p_at_capture=self.odom[max(0,len(self.odom)-1-f.latency)]
        self.filter.append(f.x-p_at_capture)
        self.xhat=p+sum(self.filter)/len(self.filter)
        if self.approach_time is None and self.xhat>=-.034:
            self.approach_time=t
            self.events.append(('slow',t,self.xhat))
        if self.approach_time is not None:
            slow=min(1.,(t-self.approach_time)/.42)
            scale*=1.+(self.slow_factor-1.)*slow
            if self.brake_time is None and self.xhat*1000>=self.threshold_mm:
                self.brake_time=t
                self.events.append(('brake',t,self.xhat))
        hold=1. if self.brake_time is None else max(0.,1.-(t-self.brake_time)/self.ramp)
        return scale*hold,hold

    def act(self,f):
        t,x,y,yaw,vx,vy,pitch,pitch_rate,_=f
        u,a=projection(x,y)
        e=float(arena.track_error(x,y))
        v=vx*math.cos(a)+vy*math.sin(a)
        de=vx*math.sin(a)-vy*math.cos(a)
        self.window.append((e,wrap(a-yaw),v))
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
            if self.profile=="robust":
                bias=clip(2.1*(he+es*35)+rate*1.2,.09)
            else:
                bias=clip(1.5*(he+es*50)+rate*1.2,.09)
            delta=clip(-10.*e-.15*de,.1)
        scale,hold=self._pace(f,u)
        delta*=hold
        w=math.tau*self.hz*max(0.,t-.15)
        si,co=math.sin(w),math.cos(w+self.phase)
        lean=.09*min(1.,t/.3)
        stabilization=clip(1.6*pitch+.06*pitch_rate,.25)
        out=self.zero.astype(np.float64)
        for j,side in [(0,1.),(9,-1.)]:
            stride=(self.amp*side-bias)*si*scale
            lift=self.lift*max(0.,-co*side)*scale
            out[j+1]+=delta+flat*scale+side*(exit_rate*si+approach*math.cos(w))*scale
            out[j+2]+=side*(stride+lift+lean)
            out[j+3]+=side*2*lift
            out[j+4]+=side*(-stride+lift-lean+stabilization)
        return out


class PrecisionStop(Audit):
    """Step the original FT model in 4 x 5 ms. Score truth cannot trigger braking."""
    def __init__(self,bot,*,profile='standard',noise_mm=0.,yaw_noise_deg=0.,delay_steps=0,seed=812,
                 bias_mm=(0.,0.),yaw_bias_deg=0.,speed_noise_mm_s=0.,record_actions=False):
        super().__init__(bot,settle=True,noise_mm=noise_mm,yaw_noise_deg=yaw_noise_deg,
                         delay_steps=delay_steps,seed=seed,record_actions=record_actions)
        self.sensor=Perception(seed,noise_mm,yaw_noise_deg,delay_steps,bias_mm,yaw_bias_deg,speed_noise_mm_s)
        self.control=MeasuredPolicy(bot.form,bot.zero,profile)
        self.stop_mm=self.stop_peak_mm=self.last4_speed_mm_s=None
        self.line_pass=self.stop_pass=False

    def _action(self):
        raise RuntimeError('Use only the isolated measured command policy')

    def step(self):
        b=self.bot
        if self.done:return b.state()
        prev=b.state()
        for _ in range(4):
            f=self.sensor.read(b.d)
            target=self.control.act(f)
            if not np.isfinite(target).all() or np.any(target<self.lo) or np.any(target>self.hi):
                raise FloatingPointError('Reference invalid or outside physical target limits')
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
        if not self.complete and (self.winding>math.tau-.48 and prev['x']<0<=s['x'] and
                abs(s['y'])<.25 and self.progress_m>=L-1e-10):
            self.complete=True
            self.lap_samples=len(self.trace)
            self.lap_seconds=self.seconds
            self.lap_peak_mm,self.lap_rms_mm=self.max_mm,self.rms_mm
        braking=self.control.brake_time
        if braking is not None:
            self.reason='stopping'
            if self.seconds-braking>=4.50-1e-8:
                self.done=True
                self.line_pass=self.complete and self.max_mm<=5.
                self.stop_mm=self.trace[-1][-1]
                if self.complete:
                    self.stop_peak_mm=max(row[-1] for row in self.trace[self.lap_samples-1:])
                self.last4_speed_mm_s=max(1000*math.hypot(r[8],r[9]) for r in self.trace[-801:])
                self.stop_pass=self.complete and self.stop_peak_mm<=5. and self.last4_speed_mm_s<5.
                self.success=self.line_pass and self.stop_pass
                self.reason=('verified' if self.success else 'no_crossing' if not self.complete else
                             'tracking_limit' if not self.line_pass else 'parking_limit')
        elif self.seconds>=600.:
            self.done=True
            self.reason='timeout'
        return s


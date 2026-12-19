"""75 Hz position commands. Controller sees measured Frame and nominal time only."""
from pathlib import Path
import sys
from dataclasses import dataclass
from collections import deque
import math
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from bench_act import HeldControl, np
from precision_stop import MeasuredPolicy,projection,clip
import arena

DT=.005
NOMINAL=.006005265953265889
# The nominal control horizon is the projected actuation instant plus the
# midpoint of the affected block of *discrete* 5 ms simulation samples.
HORIZON= NOMINAL + (1/75-DT)*.5


@dataclass(frozen=True)
class Plan:
    amp:float=.22
    window:int=12
    align:bool=False
    lead:float=0.
    pitch:float=0.
    phase:float=0.
    steer:float=1.
    slow:float=.71
    lift:float=.25
    hz:float=5.5
    gait_phase:float=-.92
    brake:float=.1
    hip:float=0.


class Predict(MeasuredPolicy):
    """Estimate + forecast from past/present frames. Never queries a robot."""
    def __init__(self,form,zero,plan):
        super().__init__(form,zero,'standard')
        self.plan=plan
        self.amp,self.lift,self.hz,self.phase=plan.amp,plan.lift,plan.hz,plan.gait_phase
        self.window=deque(maxlen=round(200/self.hz))
        self.threshold_mm=plan.brake
        self.slow_factor=plan.slow
        self.samples=deque(maxlen=plan.window)
        self.pos=deque(maxlen=128)
        self.real_frame=None

    def _pace(self,forecast,u):
        # No phase advance of stop clocks or distance to the stopping point.
        f=self.real_frame
        return super()._pace(f,projection(f.x,f.y)[0])

    def observe(self,f):
        p=self.plan
        dx,dy=self.pos[-1] if self.pos else (0.,0.)
        dx+=DT*f.vx
        dy+=DT*f.vy
        self.pos.append((dx,dy))
        px,py=self.pos[-1-f.latency] if p.align else (dx,dy)
        self.samples.append((f.x-px,f.y-py))
        x=sum(a for a,b in self.samples)/len(self.samples)+dx
        y=sum(b for a,b in self.samples)/len(self.samples)+dy
        return f._replace(x=x,y=y,latency=0 if p.align else f.latency)

    def act(self,f):
        self.real_frame=r=self.observe(f)
        p=self.plan
        forecast=r._replace(x=r.x+p.lead*HORIZON*r.vx,y=r.y+p.lead*HORIZON*r.vy,
                    pitch=r.pitch+p.pitch*HORIZON*r.pitch_rate,clock=f.clock+p.phase*HORIZON)
        q=super().act(forecast)
        if p.steer!=1.:
            # Isolate the common differential component after cancelling
            # alternate foot lift and opposite lean. No additional speed term.
            z=q-self.zero
            d=.5*(z[2]+z[11]-.5*(z[3]+z[12]))*(p.steer-1)
            q[2]+=d
            q[11]+=d
            q[4]-=d
            q[13]-=d
        if p.hip:
            # Small immediate bilateral hip-roll correction on top of the
            # standard stride-averaged feedback. Uses estimated lateral state.
            if not self.walk:raise ValueError('Reserved for walking')
            _,a=projection(forecast.x,forecast.y)
            e=float(arena.track_error(forecast.x,forecast.y))
            de=forecast.vx*math.sin(a)-forecast.vy*math.cos(a)
            hold=1. if self.brake_time is None else max(0.,1.-(f.clock-self.brake_time)/self.ramp)
            scale=min(1.,max(0.,f.clock-.15)/.4)
            d=clip(-p.hip*(e+.012*de),.020)*hold*scale
            q[1]+=d
            q[10]+=d
        return q


def controller(form,zero,names,plan):
    # Reuse existing 14-axis, signed, nearest-integer 4096-count mapper.
    return HeldControl(Predict(form,zero,plan),names,75,'round')


WALK=Plan(amp=.155,window=1,slow=.78,lift=.175,hz=5.6,gait_phase=-1.1,brake=.8)


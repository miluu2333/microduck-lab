"""Experiment-side sensor. Test case, noise and drift stay outside LocalDock."""
from dataclasses import dataclass
import math, random
from local_home import Fix

CASES=('fixed','blind','drift','zero')

@dataclass(frozen=True)
class SimulationSetup:
    offset_mm: tuple
    drift_mm_per_s: tuple
    sigma_mm: float
    noise_seed: int
    direction_seed: int|None

def setup(case,form):
    if case not in CASES or form not in ('walk','roll'):
        raise ValueError((case,form))
    seed=44001+(1000 if form=='roll' else 0)
    bias=(8.,0.)
    slope=(0.,0.)
    direction=None
    if case=='blind':
        # Draw a direction separately from the location noise and policy RNG.
        direction=seed+773
        angle=random.Random(direction).uniform(-math.pi,math.pi)
        bias=(8*math.cos(angle),8*math.sin(angle))
        seed+=93
    elif case=='drift':
        slope=(.10,-.08)
    elif case=='zero':
        bias=(0.,0.)
    return SimulationSetup(bias,slope,.35,seed,direction)

class PositionSource:
    def __init__(self,configuration):
        self.config=configuration
        self.rng=random.Random(configuration.noise_seed)
        self.fixes=[]

    def observe(self,t,x,y,yaw,vx):
        if self.fixes and t<=self.fixes[-1].t:
            raise ValueError('non-increasing measurement clock')
        cfg=self.config
        pair=tuple(position+(bias+rate*max(0.,t)+self.rng.gauss(0.,cfg.sigma_mm))*.001
                   for position,bias,rate in zip((x,y),cfg.offset_mm,cfg.drift_mm_per_s))
        # Independent quantized instrument channels; no true yaw/speed bypass.
        heading=math.radians(round(math.degrees(yaw)*10)/10)
        speed=round(vx*10000)/10000
        sample=Fix(t,*pair,heading,speed).checked()
        self.fixes.append(sample)
        return sample

    def collect_before_release(self,robot):
        # Static fixture, same start position as the ordinary STAND initialization.
        # Capture precedes the free-running model clock and consumes no motion command.
        s=robot.state()
        return [self.observe((i-100)*.02,s['x'],s['y'],s['yaw'],s['vx']) for i in range(100)]

    def read(self,robot):
        s=robot.state()
        return self.observe(s['t'],s['x'],s['y'],s['yaw'],s['vx'])


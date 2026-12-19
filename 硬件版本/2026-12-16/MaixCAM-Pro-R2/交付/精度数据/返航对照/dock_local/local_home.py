"""Measured-home interface for the unmodified precision/FineReturn controller.

All planar positions exposed to the policy are in the sensor frame. The private
MuJoCo predictor may use copied model coordinates to produce relative motions.
No physical pose, bias, or score is passed into Home or LocalDock.
"""
from dataclasses import dataclass
from statistics import stdev
from math import fsum, isfinite, hypot, atan2, sin, cos
from copy import copy
from fine_return import FineReturn


@dataclass(frozen=True)
class Fix:
    t: float
    x: float
    y: float
    yaw_rad: float = 0.
    forward_m_s: float = 0.

    def checked(self):
        if not all(map(isfinite, (self.t, self.x, self.y, self.yaw_rad, self.forward_m_s))):
            raise ValueError('non-finite pose')
        return self


@dataclass(frozen=True)
class Home:
    x: float
    y: float
    sigma_x_mm: float
    sigma_y_mm: float
    halves_mm: float

    @staticmethod
    def acquire(samples):
        """Require an intact 2 s stationary capture at 50 Hz. No sample removal."""
        samples = tuple(s.checked() for s in samples)
        if len(samples) != 100:
            raise ValueError('expected 100 startup samples')
        if any(abs(b.t-a.t-.02)>1e-6 for a,b in zip(samples,samples[1:])):
            raise ValueError('bad capture timestamps')
        xs,ys = (tuple(getattr(s,k) for s in samples) for k in ('x','y'))
        mx,my = fsum(xs)/100,fsum(ys)/100
        sx,sy = 1000*stdev(xs),1000*stdev(ys)
        delta = 1000*hypot((fsum(xs[:50])-fsum(xs[50:]))/50,
                           (fsum(ys[:50])-fsum(ys[50:]))/50)
        if max(sx,sy)>1.0 or delta>1.0:
            raise ValueError('unstable startup fixes')
        return Home(mx,my,sx,sy,delta)

    @property
    def xy(self):
        return self.x,self.y


def _observed(raw,xy,yaw,forward):
    # Only the clock and physical safety interlocks come through directly.
    return dict(t=raw['t'],x=float(xy[0]),y=float(xy[1]),yaw=yaw,
                vx=forward,fallen=raw['fallen'],contact=raw['contact'])


class _FTAdapter:
    """Proxy the physical fields required by fine_return._forecast and advance."""
    _fields=frozenset(('form','m','d','bam','base','obs','last','_renderer'))
    def __init__(self,robot):
        self._physical=robot

    def __getattr__(self,name):
        if name not in self._fields:
            raise AttributeError(name)
        return getattr(self._physical,name)

    def __setattr__(self,name,value):
        if name in self._fields:
            raise AttributeError('cannot overwrite the live plant via the measurement port')
        object.__setattr__(self,name,value)


class _DisplacementModel(_FTAdapter):
    """Clone-only predictor, never consults the sensor during candidate search."""
    def __init__(self,model,fix,start):
        super().__init__(model)
        self._anchor=fix
        self._start=start

    def __setattr__(self,name,value):
        if name in self._fields:
            # _forecast replaces fields only on its private copy.
            setattr(self._physical,name,value)
        else:
            object.__setattr__(self,name,value)

    def _relative(self,s):
        x=self._anchor.x+(s['x']-self._start[0])
        y=self._anchor.y+(s['y']-self._start[1])
        yaw=self._anchor.yaw_rad+(s['yaw']-self._start[2])
        return _observed(s,(x,y),atan2(sin(yaw),cos(yaw)),s['vx'])

    def state(self):
        return self._relative(self._physical.state())

    def step(self,*args):
        return self._relative(self._physical.step(*args))


class MeasuredFT(_FTAdapter):
    """One external fix per physical control boundary, shared by repeated reads."""
    def __init__(self,physical,read_fix):
        super().__init__(physical)
        self._read_fix=read_fix
        self._latest=None

    def _update(self,s):
        if self._latest is None or self._latest.t!=s['t']:
            fix=self._read_fix().checked()
            if fix.t!=s['t']:
                raise ValueError('stale or misaligned localization fix')
            self._latest=fix
        obs=self._latest
        return _observed(s,(obs.x,obs.y),obs.yaw_rad,obs.forward_m_s)

    def state(self):
        return self._update(self._physical.state())

    def step(self,*args):
        return self._update(self._physical.step(*args))

    def __copy__(self):
        # The forward model needs an internal displacement origin, never a
        # physical docking target. Candidate motion is expressed in the fix frame.
        self.state()
        clone=copy(self._physical)
        state=clone.state()
        return _DisplacementModel(clone,self._latest,(state['x'],state['y'],state['yaw']))


class LocalDock(FineReturn):
    """Keep the original action search, joint updates, gates and stop rule."""
    def __init__(self,port,home):
        if not isinstance(port,MeasuredFT) or not isinstance(home,Home):
            raise TypeError('requires a measured plant and a captured Home')
        super().__init__(port,origin=home.xy,background=False)

    def estimate(self):
        return self.origin  # already in the coordinate system of the fixes


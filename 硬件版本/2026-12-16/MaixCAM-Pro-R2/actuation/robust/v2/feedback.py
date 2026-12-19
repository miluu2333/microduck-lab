"""Development policies derived from the frozen v1 policy. No score or bus input."""
from dataclasses import dataclass,replace
from holdout2 import HERE
from validate_robust import verify
from control import Plan,Predict,HORIZON,projection,np,clip
from bench_act import HeldControl
import arena,math

@dataclass(frozen=True)
class Option(Plan):
    turn:float=0.       # Extra bounded bilateral hip roll / heading error
    cap:float=.075      # Walking alternating roll saturation (rad)
    diff:float=0.       # Hip pitch differential trim / heading error
    ay:float=0.         # Correction for lateral offset above the gait mean
    av:float=0.         # Extra lateral damping
    ankle:float=0.      # Bounded anti-lean trim reserved for experiments


class Feedback(Predict):
    def _pace(self,f,u):
        self.scale,self.hold=super()._pace(f,u)
        return self.scale,self.hold

    def act(self,f):
        q=super().act(f)
        p=self.plan
        es,he,_=(sum(a)/len(self.window) for a in zip(*self.window))
        t=math.tau*self.hz*max(0.,f.clock+p.phase*HORIZON-.15)
        si,co=math.sin(t),math.cos(t)
        r=self.real_frame
        x,y=r.x+p.lead*HORIZON*r.vx,r.y+p.lead*HORIZON*r.vy
        a=projection(x,y)[1]
        e=float(arena.track_error(x,y))
        de=r.vx*math.sin(a)-r.vy*math.cos(a)
        extra=0.
        if self.walk:
            extra=(clip(28*es,p.cap)-clip(28*es,.075))*(co-si)*self.scale
        shared=clip(p.turn*he,.025)*self.scale
        shared+=clip(-p.ay*(e-es)-p.av*de,.02)*self.hold*min(1.,max(0.,f.clock-.15)/.4)
        q[1]+=shared+extra
        q[10]+=shared-extra
        # Preserve nominal common stride size and ankle-pitch cancellation.
        d=-clip(p.diff*he,.025)*si*self.scale
        q[2]+=d
        q[11]+=d
        q[4]-=d
        q[13]-=d
        return q


def host(form,zero,names,option,encoding='round'):
    return HeldControl(Feedback(form,zero,option),names,75,encoding)

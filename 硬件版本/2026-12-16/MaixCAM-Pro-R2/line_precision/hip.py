"""Action-only, 200 Hz hip-roll correction on top of 50 Hz reference."""
from velocity import *
from contextlib import contextmanager

class Hip:
    def __init__(self,bot,kp=8,kd=.3,cap=.10):
        self.bot=bot
        self.kp,self.kd,self.cap=kp,kd,cap
        self.actions=[]
    def feedback(self):
        d=self.bot.d
        x,y=d.qpos[:2]
        u,a=projection(x,y)
        e=float(arena.track_error(x,y))
        de=d.qvel[0]*math.sin(a)-d.qvel[1]*math.cos(a)
        return clip(-self.kp*e-self.kd*de,self.cap)
    @contextmanager
    def applied(self):
        bam=self.bot.bam
        default=bam.update
        def corrected():
            ref=bam.q_target.copy()
            delta=self.feedback()
            bam.q_target[[1,10]]+=delta
            self.actions.append(bam.q_target.copy())
            try:default()
            finally:bam.q_target[:]=ref
        bam.update=corrected
        try:yield self
        finally:bam.update=default

def probe(form,cap=4.):
    b=plant.make_plant('ft',form)
    for k,d in [(0.,0.),(3,.1),(6,.2),(10,.25),(15,.35),(20,.55),(40,1.),(-6,-.2),(-3,-.1),(3,0.),(0.,.25),(10,.6),(20,.2),(50,.3),(75,.5),(0.,.5)]:
        b.reset()
        p=Velocity(form)
        with Hip(b,k,d).applied():
            m,path,e,a=run(b,p,cap=cap)
        print('%4s kp%5.1f kd%4.2f t%4.2f x%4.2f max%5.1f rms%5.1f avg%5.1f sway%4.1f h%4.2f'%(form,k,d,m['seconds'],a[-1,-1],m['max_mm'],m['rms_mm'],e.mean(),np.std(e[36:]-e[:-36])*.5,path[-1,3]),flush=True)
    b.close()
if __name__=='__main__':probe(sys.argv[1])

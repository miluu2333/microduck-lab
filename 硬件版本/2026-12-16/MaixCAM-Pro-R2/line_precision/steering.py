from sample import *
from collections import deque
class Steer(Wave):
    def __init__(self,b,*,gain=1.,cross=25.,lead=.15,rate_ff=1.,offset=0.,channel="flat",limit=.09,correct=None,**kw):
        super().__init__(b,**kw)
        self.gain,self.cross,self.lead,self.rate_ff,self.offset=gain,cross,lead,rate_ff,offset
        self.channel=channel
        self.limit=limit
        self.correct=correct or {}
        self.window=deque(maxlen=round(200/self.hz))
        self.log=[]
    def act(self):
        b,d=self.bot,self.bot.d
        x,y=d.qpos[:2]
        u,a=projection(x,y)
        e=float(arena.track_error(x,y))
        q0,qx,qy,qz=d.qpos[3:7]
        yaw=math.atan2(2*(q0*qz+qx*qy),1-2*(qy*qy+qz*qz))
        vx=d.qvel[0]*math.cos(a)+d.qvel[1]*math.sin(a)
        self.window.append((e,wrap(a-yaw),vx))
        n=len(self.window)
        es,he,v=(sum(c)/n for c in zip(*self.window))
        v=clip(v,.13)
        rate=wrap(tangent(u+v*(self.lead+.22))-tangent(u+v*(self.lead-.22)))/.44
        cmd=clip(self.gain*(he+es*self.cross)+rate*self.rate_ff+self.offset,self.limit)
        setattr(self,self.channel,cmd)
        for key,(k,d,ff,cap) in self.correct.items():
            setattr(self,key,clip(k*es+d*he+rate*ff,cap))
        self.log.append([es,he,v,rate,cmd])
        return super().act()
def quick(f,cfg,group,t=12):
    b=plant.make_plant('ft',f)
    for g in group:
        args={**cfg,**g}
        m,path,e,a,tr,q=one(b,cap=t,cls=Steer,**args)
    b.close()

BASE=dict(lean=.09,posture=1.6,bal=.06,hz=5.5,amp=.2,lift=.25,phase=-.92)

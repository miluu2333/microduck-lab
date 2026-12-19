"""FT simulator-truth feedback. Only vx/wz inputs to the stock policy."""
from bench import *

def clip(x,b=.55):return min(b,max(-b,x))
class Velocity:
    def __init__(self,form,v=None,*,kp=12.,hd=1.,kd=3.,bias=0.,alpha=.09,ff=.25,tilt=-.24):
        self.v=v or (.215 if form=='walk' else .235)
        self.kp,self.hd,self.kd,self.bias,self.alpha,self.ff,self.tilt=kp,hd,kd,bias,alpha,ff,tilt
        self.speed=self.eref=self.yaw_ref=self.ep=self.s=0.
    def __call__(self,state):
        x,y=state['x'],state['y']
        u,a=projection(x,y)
        err=float(arena.track_error(x,y))
        ds=(u-self.s+L/2)%L-L/2
        self.speed+=.08*(ds/.02-self.speed)
        self.eref+=self.alpha*((err-self.ep)/.02-self.eref)
        self.ep=err
        self.s=u
        a0=tangent(u+self.speed*self.ff)
        rate=wrap(tangent(u+self.speed*(self.ff+.15))-tangent(u+self.speed*(self.ff-.15)))/.30
        w=clip(rate+self.hd*wrap(a0-self.yaw_ref+self.bias)+self.kp*err+self.kd*self.eref)
        self.yaw_ref=wrap(self.yaw_ref+w*.02)
        return self.v,w,0.,self.tilt

def test(form,configs):
    bot=plant.make_plant('ft',form)
    for tag,args in configs:
        bot.reset()
        pol=Velocity(form,**args)
        m,path,e,a=run(bot,pol,tag=tag)
        print(form,tag,args,'finished',m['complete'],'time %.2f peak %.3f rms %.3f bias %.3f swing %.3f'%(m['seconds'],m['max_mm'],m['rms_mm'],e.mean(),np.std(e[36:]-e[:-36])*.5),flush=True)
    bot.close()

if __name__=='__main__':
    test(sys.argv[1],[('speed0',{}),('speed1',dict(kp=24,hd=.5,kd=7,alpha=.065,ff=.08)),('speed2',dict(kp=40,hd=0,kd=10,alpha=.09,ff=.2))])

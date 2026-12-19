from hip import *
class Wave(Hip):
    """Symmetric low-lift / bilateral swizzle joint references."""
    def __init__(self,bot,*,amp=.07,lift=.1,hz=3.,phase=0.,lean=0.,tilt=0.,pitch=0.,kp=0.,kd=0.,steer=0.,side=0.,posture=0.,bal=0.,neck=0.,splay=0.,bias=0.,trim=0.,exit_rate=0.,approach=0.,flat=0.,extra=0.):
        super().__init__(bot,kp=kp,kd=kd,cap=.16)
        self.amp,self.lift,self.hz,self.phase=amp,lift,hz,phase
        self.lean,self.tilt,self.pitch=lean,tilt,pitch
        self.steer,self.side,self.posture,self.bal=steer,side,posture,bal
        self.neck,self.splay,self.bias,self.trim=neck,splay,bias,trim
        self.exit_rate,self.approach=exit_rate,approach
        self.flat,self.extra=flat,extra
        self.walk=bot.form=='walk'
        self.trace=[]
        self.heading=self.speed=self.lateral=0.
    def act(self):
        b,d=self.bot,self.bot.d
        x,y,z=d.qpos[:3]
        u,a=projection(x,y)
        e=float(arena.track_error(x,y))
        de=d.qvel[0]*math.sin(a)-d.qvel[1]*math.cos(a)
        vx=d.qvel[0]*math.cos(a)+d.qvel[1]*math.sin(a)
        q0,qx,qy,qz=d.qpos[3:7]
        yaw=math.atan2(2*(q0*qz+qx*qy),1-2*(qy*qy+qz*qz))
        roll=math.atan2(2*(q0*qx+qy*qz),1-2*(qx*qx+qy*qy))
        pitch=math.asin(clip(2*(q0*qy-qz*qx),1.))
        rollrate,pitchrate,yawrate=d.qvel[3:6]
        self.trace.append([d.time,roll,pitch,yaw,de,vx,rollrate,pitchrate,yawrate,d.ncon])
        delta=clip(-self.kp*e-self.kd*de,.1)
        out=b.zero.astype(np.float64)
        out[5]+=self.neck
        out[6]-=self.tilt
        r=max(0.,d.time-.15)
        scale=min(1.,r/.4)
        w=math.tau*self.hz*r
        si,co=math.sin(w),math.cos(w+self.phase)
        sh=self.lean*min(1.,d.time/.3)
        stabilizer=clip(self.posture*pitch+self.bal*pitchrate,.25)
        for j,sgn in [(0,1.),(9,-1.)]:
            if True:
                p=(self.amp*sgn-self.bias)*si*scale
                k=self.lift*max(0.,-co*sgn)*scale
                out[j]+=sgn*self.steer*si*scale+self.trim*scale+self.extra*sgn*math.cos(w)*scale
                out[j+1]+=delta+self.flat*scale+self.splay*sgn+self.side*co*scale+sgn*(self.exit_rate*si+self.approach*math.cos(w))*scale
                out[j+2]+=sgn*(p+k+sh)
                out[j+3]+=sgn*2*k
                out[j+4]+=sgn*(-p+k-sh+self.pitch+stabilizer)
            else:
                out[j]+=-sgn*self.lift*co*scale+self.steer
                out[j+1]+=sgn*(self.amp*si*scale+self.splay)+delta
                out[j+2]+=sgn*sh
                out[j+4]+=sgn*(-sh+self.pitch+stabilizer)
        return out
    @contextmanager
    def applied(self):
        bam=self.bot.bam
        default=bam.update
        def corrected():
            ref=bam.q_target.copy()
            bam.q_target[:]=self.act()
            self.actions.append(bam.q_target.copy())
            try:default()
            finally:bam.q_target[:]=ref
        bam.update=corrected
        try:yield self
        finally:bam.update=default

def one(b,cap=4.,tag=None,cls=Wave,**cfg):
    b.reset()
    p=cls(b,**cfg)
    with p.applied():
        m,path,e,a=run(b,lambda s:(.12,0.,0.,0.),cap=cap,tag=tag)
    tr=np.asarray(p.trace)
    pitch,roll,yaw=tr[:,2]*57.3,tr[:,1]*57.3,tr[:,3]*57.3
    print('%4s t%4.1f s%5.2f max%5.1f rms%5.1f bias%5.1f sway%4.1f roll%5.1f pitch%5.1f yaw%5.1f'%(b.form,m['seconds'],a[-1,-1],m['max_mm'],m['rms_mm'],e.mean(),np.std(e[36:]-e[:-36])*.5,np.max(abs(roll)),pitch[-1],yaw[-1]),cfg,flush=True)
    return m,path,e,a,tr,np.asarray(p.actions)
def evaluate(f):
    b=plant.make_plant('ft',f)
    for hz in [3.,4.5,2.]:
        for amp,lift in [(.05,.06),(.08,.12),(.12,.18),(.16,.24),(.08,.24),(.12,.08)]:
            one(b,cap=3.,hz=hz,amp=amp,lift=lift)
    b.close()
if __name__=='__main__':evaluate(sys.argv[1])

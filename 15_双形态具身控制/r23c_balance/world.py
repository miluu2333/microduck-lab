"""R23C: CPU-only closed loop. No base actuation, teleports, or mid-trial resets."""
from common import *
import numpy as np
import mujoco as mj
from bam.model import load_model
from bam.mujoco import MujocoController
HD=MODEL/'1910_m6.json'
if not HD.is_file():HD=SRC/'mjlab_microduck/robot/hd1910/1910_m6.json'
HOME=np.array([0,-.087,-.458,-.005,.453,.349,.349,0,0,0,.087,.458,.005,-.453])
Q=np.sqrt(.5)
ROT=dict(upright=[1,0,0,0],front=[Q,0,Q,0],back=[Q,0,-Q,0],left=[Q,-Q,0,0],right=[Q,Q,0,0],inverted=[0,1,0,0])
def symmetric(y=0,r=-.0873,h=-.34,k=.04,a=None,n=.25,p=.25):
    if a is None:a=k-h
    return np.array([y,r,h,k,a,n,p,0.,0.,-y,-r,-h,-k,-a],float)
def nominal(name):return name,HOME.copy(),np.array(ROT[name])
def unit(x):return x/np.linalg.norm(x)
def scenarios(s,n=12,seed=20261231,main=True,randomize=True):
    if main:
        for name in ROT: yield nominal(name)
    rng=np.random.default_rng(seed)
    j=0;tried=0
    while j<n:
        q=rng.uniform(s.lo+.01,s.hi-.01) if randomize else HOME.copy()
        rot=unit(rng.normal(size=4))
        tried+=1
        if tried>n*100:raise RuntimeError('no valid collision-free initial positions')
        if s.overlap(q):continue
        yield f'r{j:03d}',q,rot
        j+=1
def deg(z):return math.degrees(math.acos(max(-1.,min(1.,z))))
def wrap_name(s):return s.rsplit('/',1)[-1]
class Sim:
    def __init__(self,fast=True,source='mjlab',servo=7.4,*,compiled=None):
        if source=='mjlab' and not (MODEL/'mjlab.mjb').is_file():source='scene'
        self.source=source
        if compiled is not None:m=compiled
        elif source=='mjlab':
            m=mj.MjModel.from_binary_path(str(MODEL/'mjlab.mjb'))
        else:m=mj.MjModel.from_xml_path(str(MODEL/(source+'.xml')))
        self.m=m;self.d=mj.MjData(m)
        self.names=[m.actuator(i).name for i in range(m.nu)]
        self.q=m.jnt_qposadr[m.actuator_trnid[:,0]]
        self.v=m.jnt_dofadr[m.actuator_trnid[:,0]]
        self.lo,self.hi=m.jnt_range[m.actuator_trnid[:,0]].T.copy()
        self.base=1
        motor=load_model(str(HD));motor.actuator.kp=5.;motor.actuator.vin=servo;motor.actuator.max_current=None
        self.bam=MujocoController(motor,self.names,m,self.d,.10,6.8)
        self.fast=None
        if fast:
            from fast14 import Fast
            self.fast=Fast(self)
        self.geo=[wrap_name(m.geom(i).name) for i in range(m.ngeom)]
        self.ids=[i for i in range(1,m.ngeom) if m.geom_conaffinity[i]&1]
        self.soles={self.geo.index(n+'_foot_collision') for n in ('left','right')}
        self.skull={i for i in self.ids if m.geom_bodyid[i]==10}
        self.ground=0
        self.fr0=m.geom_friction[:,0].copy()
        self.i0=m.body_inertia.copy();self.p0=m.body_ipos.copy();self.q0=m.body_iquat.copy()
        self.m0=m.body_mass.copy()
        assert m.geom(0).name=='floor' and wrap_name(m.body(10).name)=='jaw_soft' and m.nu==14
        self.lastgoal=np.zeros(14)
        self.rate=None
        self.delay=0
    def vary(self,pack_g=55.,mu=1.,head=1.,volt=7.4,delay=0,kp=5.,rate=None):
        """Recompute trunk COM, full tensor and principal axes for battery mass change."""
        m=self.m
        self.delay=delay; self.rate=rate
        m.body_mass[:]=self.m0;m.body_ipos[:]=self.p0;m.body_inertia[:]=self.i0;m.body_iquat[:]=self.q0
        delta=(pack_g-read(MODEL/'build.json')['pack_g'])*.001
        if abs(delta)>1.e-8:
            T=np.zeros(9);mj.mju_quat2Mat(T,self.q0[1]);T=T.reshape(3,3)
            p1=self.p0[1];pb=np.array([-.0071,0,.0472]);w=self.m0[1];p=(w*p1+delta*pb)/(w+delta)
            r=p1-pb;size=np.array([.016,.068,.021])
            I=T@np.diag(self.i0[1])@T.T+delta*np.diag((size@size-size*size)/12)+(w*delta/(w+delta))*(np.eye(3)*(r@r)-np.outer(r,r))
            vals,R=np.linalg.eigh(I); R[:,2]*=np.linalg.det(R)
            m.body_inertia[1]=vals;m.body_ipos[1]=p;m.body_mass[1]=w+delta;mj.mju_mat2Quat(m.body_iquat[1],np.ascontiguousarray(R.ravel()))
        m.body_mass[7:11]*=head;m.body_inertia[7:11]*=head
        m.geom_friction[:,0]=self.fr0*mu
        self.bam.model.actuator.vin=volt;self.bam.model.actuator.kp=kp
        mj.mj_setConst(m,self.d)
    def reset(self,joints,rot,z=.4):
        m,d=self.m,self.d
        mj.mj_resetData(m,d)
        m.dof_damping[6:]=0;m.dof_frictionloss[6:]=0
        d.qpos[:3]=[0,0,z];d.qpos[3:7]=unit(rot);d.qpos[7:]=np.clip(joints,self.lo,self.hi)
        self.bam.reset();self.bam.q_target[:]=d.qpos[7:]
        self.bam.model.actuator.duty_cycle=np.zeros(14)
        self.lastgoal=d.qpos[7:].copy()
        self.oldergoal=self.lastgoal.copy()
        if self.fast:self.fast.reset()
        mj.mj_forward(m,d)
    def overlap(self,joints):
        self.reset(joints,np.array(ROT['upright']))
        return self.d.ncon>0 and self.d.contact.dist.min() < -.0002
    def bottom(self):
        m,d=self.m,self.d
        low=1.
        for i in self.ids:
            v=d.geom_xmat[i,6:9]
            if m.geom_type[i]==mj.mjtGeom.mjGEOM_MESH:
                mid=m.geom_dataid[i]; a=m.mesh_vertadr[mid]
                extent=(m.mesh_vert[a:a+m.mesh_vertnum[mid]]@v).min()
            else:extent=-(np.abs(v)@m.geom_size[i])
            low=min(low,d.geom_xpos[i,2]+extent)
        return low
    def release(self,case,rec=None,settle=40,clear=.004):
        name,joints,rot=case
        self.reset(joints,rot)
        self.d.qpos[2]+=clear-self.bottom()
        mj.mj_forward(self.m,self.d)
        for i in range(settle):
            self.step(joints)
            if rec:rec(self,'settle',joints)
    def _step(self,u,n):
        if self.fast:self.fast.step(u,n)
        else:
            self.bam.q_target[:]=u
            for _ in range(n):
                self.bam.update();mj.mj_step(self.m,self.d)
    def step(self,u):
        if self.rate is not None:u=self.lastgoal+np.clip(u-self.lastgoal,-.02*self.rate,.02*self.rate)
        if self.delay>=4:
            # At 50 Hz a lag above 20 ms straddles the two previous targets.
            if self.delay>7:raise ValueError('maximum supported delay is 35 ms')
            if self.delay>4:self._step(self.oldergoal,self.delay-4)
            self._step(self.lastgoal,8-self.delay)
        else:
            if self.delay:self._step(self.lastgoal,self.delay)
            self._step(u,4-self.delay)
        self.oldergoal=self.lastgoal
        self.lastgoal=u
    def feet(self):
        g=self.d.contact.geom
        return set(g[g[:,0]==0,1])
    def gravity(self):return -self.d.xmat[1,6:].copy()
    def tilt(self):return deg(self.d.xmat[1,8])
    def valid(self):
        d=self.d
        return (d.xmat[1,8]>=.996194698 and d.qpos[2]>.085 and d.qvel[3:6]@d.qvel[3:6]<.25 and d.qvel[:3]@d.qvel[:3]<.0025 and self.feet()==self.soles)
    def state(self):
        return [round(self.tilt(),2),round(self.d.qpos[2]*1e3,2),len(self.soles & self.feet()),[self.geo[i] for i in self.feet()-self.soles]]
    def obs(self,prev,home=HOME):
        o=np.zeros(61,np.float32)
        o[:3]=self.d.qvel[3:6];o[3:6]=-self.d.xmat[self.base,6:]
        o[6:20]=self.d.qpos[7:]-home;o[20:34]=self.d.qvel[6:];o[34:48]=prev
        return o

class Teacher:
    def __init__(self,s,name='velstand'):
        import onnxruntime as ort
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        for t in ('intra','inter'):opts.add_session_config_entry(f'session.{t}_op.allow_spinning','0')
        file=ROOT/'teachers'/(name+'.onnx')
        if not file.is_file():file=DUCK/'04_预训练策略'/(name+'.onnx')
        self.sha=sha(file);self.name=name
        self.net=ort.InferenceSession(str(file),opts,providers=['CPUExecutionProvider'])
        self.input=self.net.get_inputs()[0].name
        self.meta=self.net.get_modelmeta().custom_metadata_map
        self.home=np.fromstring(self.meta['default_joint_pos'],sep=',')
        assert self.meta['joint_names'].split(',')==[wrap_name(i) for i in s.names]
        self.reset()
    def reset(self):self.prev=np.zeros(14,dtype=np.float32)
    def __call__(self,s):
        x=s.obs(self.prev,self.home)
        self.prev=self.net.run(None,{self.input:x[None]})[0][0]
        return np.clip(self.home+self.prev,s.lo,s.hi)

if __name__=='__main__':
    for fast in (True,False):
        s=Sim(fast=fast)
        print('armature',s.m.dof_armature[6],s.lo.round(2))
        t=time.monotonic()
        for h in [-.6,-.458,-.34,-.25,-.12,-.02,.1]:
            u=symmetric(h=h,k=-.005,n=.349,p=.349)
            s.release(('stand',u,np.array(ROT['upright'])),settle=0)
            print(h,np.round(1000*s.d.subtree_com[1],1),np.round(1000*s.d.site_xpos[1],1),s.d.ncon,end='  ')
            for i in range(160):s.step(u)
            print(s.state(),np.round(s.d.qpos[7:14],2))
        print('sec',time.monotonic()-t)


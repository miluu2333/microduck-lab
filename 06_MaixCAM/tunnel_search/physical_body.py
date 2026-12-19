"""CPU MuJoCo replay, 50Hz ONNX, XML position actuators (not BAM or hardware)."""
from pathlib import Path
import math
import numpy as np
import mujoco as mj
import onnxruntime as ort
ROOT=Path(__file__).resolve().parents[2]/'07_本地仿真/maixcam_training'
class Body:
    def __init__(self,model=None):
        self.m=model if model is not None else mj.MjModel.from_xml_path(str(ROOT/'scene_maixcam.xml'));self.d=mj.MjData(self.m);mj.mj_resetDataKeyframe(self.m,self.d,self.m.key('STAND').id);mj.mj_forward(self.m,self.d)
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        self.models={k:ort.InferenceSession(str(ROOT/f),opts,providers=['CPUExecutionProvider']) for k,f in [('walk','unity_track/track0_34_corrected_candidate_sim.onnx'),('pose','guided_239_sim.onnx')]}
        names=[self.m.actuator(i).name for i in range(self.m.nu)];meta=self.models['walk'].get_modelmeta().custom_metadata_map
        self.zero=np.array(meta['default_joint_pos'].split(','),dtype=float)
        for model in self.models.values():
            md=model.get_modelmeta().custom_metadata_map
            assert md['joint_names'].split(',')==names and md['default_joint_pos']==meta['default_joint_pos'] and float(md['action_scale'])==1 and md['microduck_control_hz']=='50'
        self.q=np.array([self.m.joint(n).qposadr[0] for n in names]);self.v=np.array([self.m.joint(n).dofadr[0] for n in names]);self.last=np.zeros(14);self.sub=round(.02/self.m.opt.timestep);assert abs(self.sub*self.m.opt.timestep-.02)<1e-8
        self.floor=self.m.geom('floor').id;self.feet=[self.m.geom(s+'_foot_collision').id for s in ('left','right')];self.log=[];self.poses=[]
    def sample(self):
        rot=self.d.body('trunk_base').xmat.reshape(3,3);x,y,z=self.d.body('trunk_base').xpos
        pairs={frozenset(c.geom) for c in self.d.contact};contacts=[frozenset((self.floor,f)) in pairs for f in self.feet]
        return dict(t=float(self.d.time),x=float(x),y=float(y),z=float(z),heading=math.atan2(rot[1,0],rot[0,0]),up=float(rot[2,2]),feet=contacts)
    def tick(self,kind='walk',vx=0.,wz=0.,*,head_targets=None,head_command=None,stand_ref=None,walking_gaze=False):
        gyro0=self.d.sensor('imu_ang_vel').data.copy()
        cmd=np.zeros(4) if head_command is None else np.asarray(head_command,dtype=float)
        if cmd.shape!=(4,) or not np.isfinite(cmd).all():raise ValueError('invalid head command')
        rot=self.d.body('trunk_base').xmat.reshape(3,3);obs=np.r_[self.d.sensor('imu_ang_vel').data,-rot[2,:],self.d.qpos[self.q]-self.zero,self.d.qvel[self.v],self.last,vx,0.,wz,cmd,np.zeros(6)].astype('float32')[None,:]
        model=self.models[kind];self.last=model.run(None,{model.get_inputs()[0].name:obs})[0][0];assert np.isfinite(self.last).all();self.d.ctrl[:]=self.zero+self.last
        if stand_ref is not None:
            if kind!='pose' or vx or wz:raise ValueError('stationary simulation only')
            legs=np.r_[0:5,9:14];ref=np.asarray(stand_ref,dtype=float)
            if ref.shape!=(10,) or not np.isfinite(ref).all():raise ValueError('invalid stand reference')
            self.d.ctrl[legs]=ref;self.last[legs]=ref-self.zero[legs]
        if head_targets is not None:
            if not ((kind=='pose' and not vx and not wz) or (walking_gaze and kind=='walk' and 0<=vx<=.18 and abs(wz)<=.7)):raise ValueError('unsupported simulation gaze mode')
            joints=('neck_pitch','head_pitch','head_yaw','head_roll');values=np.asarray(head_targets,dtype=float)
            if values.shape!=(4,) or not np.isfinite(values).all():raise ValueError('invalid head targets')
            for name,value in zip(joints,values):
                lo,hi=self.m.joint(name).range
                if not lo<=value<=hi:raise ValueError('outside head range')
                index=self.m.actuator(name).id;self.d.ctrl[index]=value;self.last[index]=value-self.zero[index]
        mj.mj_step(self.m,self.d,nstep=self.sub);s=self.sample();s.update(kind=kind,vx=vx,wz=wz,gyro_avg=((gyro0+self.d.sensor('imu_ang_vel').data)*.5).tolist());self.log.append(s);self.poses.append(self.d.qpos.copy());return s
if __name__=='__main__':
    b=Body()
    for i in range(250):
        s=b.tick('pose' if i<50 else 'walk',0 if i<50 else .18)
        if i%25==24: print(s)

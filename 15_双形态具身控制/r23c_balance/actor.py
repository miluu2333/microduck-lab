"""R23C inference-only adapter. No device I/O. One instance per robot, 50 Hz."""
import numpy as np
import onnxruntime as ort
class RecurrentDuck:
    def __init__(self,path):
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        for kind in ('inter','intra'):opts.add_session_config_entry(f'session.{kind}_op.allow_spinning','0')
        self.net=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
        self.meta=self.net.get_modelmeta().custom_metadata_map
        assert self.meta['model_api'] in ('r23c_getup_recurrent_v1','r23c_getup_recurrent_v2')
        self.width=36 if self.meta['model_api'].endswith('v2') else 35
        assert self.net.get_inputs()[1].shape==[1,self.width]
        self.phases=self.meta['phase_names'].split(',')
        self.home=np.fromstring(self.meta['home_rad'],sep=',')
        self.joints=self.meta['joint_names'].split(',')
        self.reset()
    def reset(self):
        self.memory=np.zeros((1,self.width),np.float32);self.phase='idle'
        self.orders=dict(front=0,back=0,side=0);self.last=None
    def act(self,features):
        x=np.asarray(features,dtype=np.float32).reshape(-1)[:34].reshape(1,34)
        if not np.isfinite(x).all():raise ValueError('nonfinite observation')
        u,self.memory=self.net.run(None,dict(obs=x,memory=self.memory))
        if not np.isfinite(self.memory).all():raise ValueError('nonfinite model state')
        ph=self.phases[int(self.memory[0,0])]
        if ph=='side' and self.phase!=ph:self.orders['side']+=1
        self.phase=ph
        self.orders['front']=int(self.memory[0,3]);self.orders['back']=int(self.memory[0,4])
        self.last=u[0].astype(np.float64)
        return self.last
    def step(self,gyro,gravity,joints,joint_vel):
        """Rad/s gyro in torso axes, downward unit gravity, Q [rad], Qdot [rad/s]."""
        return self.act(np.concatenate((gyro,gravity,np.asarray(joints)-self.home,joint_vel)))
    def __call__(self,sim):
        return self.step(sim.d.qvel[3:6],sim.gravity(),sim.d.qpos[7:],sim.d.qvel[6:])


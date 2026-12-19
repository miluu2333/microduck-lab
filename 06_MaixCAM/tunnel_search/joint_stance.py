"""Simulation-only stance controller for stationary scans, not for walking."""
import numpy as np

class JointStance:
    def __init__(self,body,kp,kd):
        self.b=body
        self.legs=np.r_[0:5,9:14]
        self.ref=body.zero[self.legs].copy()
        self.kp,self.kd=kp,kd

    def targets(self):
        b,i=self.b,self.legs
        error=self.ref-b.d.qpos[b.q[i]]
        correction=self.kp*error-self.kd*b.d.qvel[b.v[i]]
        return np.clip(self.ref+np.clip(correction,-.55,.55), *b.m.jnt_range[b.m.actuator_trnid[i,0]].T)

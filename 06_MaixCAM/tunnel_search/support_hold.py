"""Quasistatic two-foot support feedforward for the XML actuator experiment.
Not a hardware controller: uses simulation gravity terms and foot Jacobians.
"""
import numpy as np
import mujoco as mj

class SupportHold:
    def __init__(self,body,feedback=False):
        self.b=body;self.legs=np.r_[0:5,9:14];self.ref=body.d.qpos[body.q[self.legs]].copy();self.vertical=np.array([0.,0.,1.]);self.initial=body.d.body('trunk_base').xmat.reshape(3,3).copy();self.feedback=feedback;self.origin=body.d.qpos[:3].copy();self.q0=body.d.qpos[3:7].copy();self.mass=mj.mj_getTotalmass(body.m)
    def targets(self):
        b=self.b;m,d=b.m,b.d;J=[]
        for side in ('left','right'):
            pos=np.zeros((3,m.nv));rot=np.zeros_like(pos);mj.mj_jacSite(m,d,pos,rot,m.site(side+'_foot').id);J.append(np.vstack([pos,rot]).T)
        jt=np.hstack(J);grav=np.empty(m.nv);mj.mj_rne(m,d,0,grav)
        # Satisfy free-base equilibrium with minimal foot moments (units: N, Nm).
        scale=np.tile([1.,1.,1.,.025,.025,.025],2);rhs=grav[:6].copy()
        if self.feedback:
            # Gravity + virtual spring/damper on the free base. Privileged benchmark.
            err=self.origin-d.qpos[:3];rhs[:3]+=self.mass*(np.array([55,55,80])*err-np.array([11,11,14])*d.qvel[:3]);delta=np.zeros(3);mj.mju_subQuat(delta,self.q0,d.qpos[3:7]);rhs[3:]+=.5*delta-.08*d.qvel[3:6]
        w=scale*np.linalg.lstsq(jt[:6]*scale,rhs,rcond=1e-8)[0];torque=(grav-jt@w)[b.v[self.legs]];gain=m.actuator_gainprm[self.legs,0]
        desired=self.ref+torque/gain-.035*d.qvel[b.v[self.legs]]
        return np.clip(desired,self.ref-.55,self.ref+.55)

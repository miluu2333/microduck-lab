"""Model-based quasi-static scan reference. Simulation experiment, not board code."""
import mujoco as mj
import numpy as np

class BalancedStance:
    def __init__(self,b,kp,kd,lower_mm=0):
        self.b,self.kp,self.kd=b,kp,kd
        m=b.m; d=self.plan=mj.MjData(m)
        d.qpos[:]=b.d.qpos; mj.mj_forward(m,d)
        self.i=np.r_[0:5,9:14];self.cols=np.r_[0:3,b.v[self.i]]
        self.sites=[m.site(s+'_foot').id for s in ('left','right')]
        self.pos=d.site_xpos[self.sites].copy();self.rot=d.site_xmat[self.sites].reshape(2,3,3).copy()
        # Mesh origins lie ahead of the sole sites in the neutral assembly.
        self.center=d.geom_xpos[b.feet,:2].mean(axis=0).copy()
        self.z=d.qpos[2]-lower_mm/1000;self.root=m.body('trunk_base').id
    def targets(self):
        b,i,d=self.b,self.i,self.plan;m=b.m
        d.qpos[b.q[5:9]]=b.d.qpos[b.q[5:9]]
        for _ in range(2):
            mj.mj_forward(m,d);rows=[];err=[];jt=[]
            for k,site in enumerate(self.sites):
                jp=np.zeros((3,m.nv));jr=jp.copy();mj.mj_jacSite(m,d,jp,jr,site)
                R=d.site_xmat[site].reshape(3,3);ang=.5*sum(np.cross(R[:,j],self.rot[k,:,j]) for j in range(3))
                rows.extend([jp,.1*jr]);err.extend([self.pos[k]-d.site_xpos[site],.1*ang]);jt.append(np.vstack([jp,jr]).T)
            jc=np.zeros_like(jp);mj.mj_jacSubtreeCom(m,d,jc,self.root)
            rows.extend([jc[:2],np.eye(1,m.nv,2)]);err.extend([self.center-d.subtree_com[self.root,:2],[self.z-d.qpos[2]]]);A=np.vstack(rows)[:,self.cols]
            dq=np.zeros(m.nv);dq[self.cols]=np.clip(np.linalg.lstsq(A,np.concatenate(err),rcond=1e-4)[0],-.04,.04);mj.mj_integratePos(m,d.qpos,dq,1.)
        mj.mj_forward(m,d);G=d.qfrc_bias;J=np.hstack(jt);scale=np.tile([1,1,1,.025,.025,.025],2);w=scale*np.linalg.lstsq(J[:6]*scale,G[:6],rcond=1e-8)[0];ff=(G-J@w)[b.v[i]]/m.actuator_gainprm[i,0]
        ref=d.qpos[b.q[i]];corr=self.kp*(ref-b.d.qpos[b.q[i]])-self.kd*b.d.qvel[b.v[i]]+ff
        return np.clip(ref+np.clip(corr,-.55,.55),*m.jnt_range[m.actuator_trnid[i,0]].T)

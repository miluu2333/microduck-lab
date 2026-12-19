"""Visual-inertial feedback for the FT simulator. No simulator state or scorer input."""
from __future__ import annotations
import math
from collections import deque
from typing import NamedTuple
import numpy as np
import mujoco as mj
from pixels import locate,wrap,FrameError
from precision_stop import Frame

DT=.005

class Vision:
    def __init__(self,head_zero,imu_offset,*,alpha=.72,beta=.05,gamma=0.,profile='both',codec=False,tilt_prior=None):
        self.zero=np.array(head_zero)
        self.offset=np.array(imu_offset)
        self.qimu=np.array([1.,0.,0.,0.])
        self.R=np.empty(9)
        self.omega=np.zeros(3)
        self.vimu=np.zeros(3)
        self.point=np.zeros(2)
        # Coarse initial station guess, deliberately displaced. First frame must localize.
        self.prior=(.005,-.003,.007)
        self.alpha=alpha
        self.beta=beta
        self.gamma=gamma
        self.profile=profile
        self.codec=codec
        self.tilt_prior=tilt_prior
        self.angle=0.
        self.n=0
        self.nimage=0
        self.dropped=0
        self.age=0
        self.measurements=[]
        self.inertial=[]
        self.pan=self.tilt=0.

    def inertial_step(self,gyro,accel):
        """Gyro and IMU specific force from the just-completed 5 ms interval."""
        self.omega=gyro.copy()
        if self.n>0:mj.mju_quatIntegrate(self.qimu,self.omega,DT)
        mj.mju_quat2Mat(self.R,self.qimu)
        self.vimu+=DT*(self.R.reshape(3,3)@accel)
        self.vimu[2]-=9.81*DT
        self.n+=1

    def _rotate(self,xy):
        c,s=math.cos(self.angle),math.sin(self.angle)
        return np.array([xy[0]*c-xy[1]*s,xy[0]*s+xy[1]*c])

    def read(self,t,*,fresh_gyro=None,head=None,rgb=None):
        if abs(t-self.n*DT)>1.e-5:
            raise ValueError('Inertial frame clock mismatch')
        # At each 20 ms boundary a fresh gyro is available. Between boundaries
        # the most recent measured rate predicts at most one step ahead.
        rate=self.omega if fresh_gyro is None else fresh_gyro
        q=self.qimu.copy()
        if self.n>0:mj.mju_quatIntegrate(q,rate,DT)
        mj.mju_quat2Mat(self.R,q)
        R=self.R.reshape(3,3)
        psi=math.atan2(R[1,0],R[0,0])
        pitch=math.asin(-float(np.clip(R[2,0],-1.,1.)))
        velocity=self.vimu-R@np.cross(rate,self.offset)
        vx,vy=self._rotate(velocity[:2])
        if self.n>0:
            self.point+=DT*np.array([vx,vy])
        self.age+=1
        if rgb is not None:
            if head is None or not isinstance(rgb,np.ndarray):
                raise FrameError('Missing head encoders or camera pixels')
            delta=head-self.zero
            a,b=delta[1]-delta[0],delta[2]
            # Known serial chain axes at STAND. Optical x axis is invariant to head roll.
            ray=R@np.array([math.cos(a)*math.cos(b), math.sin(b),-math.sin(a)*math.cos(b)])
            self.pan=wrap(math.atan2(ray[1],ray[0])-psi)
            self.tilt=math.asin(ray[2])
            prior=(*self.point,wrap(psi+self.angle)) if self.nimage else self.prior
            try:
                pose,info=locate(rgb,self.pan,self.tilt,prior,lane=self.profile!='grid',grid=self.profile!='lane',codec=self.codec,tilt_prior=self.tilt_prior)
                residual=np.subtract(pose[:2],self.point)
                if self.nimage and (np.linalg.norm(residual)>.022 or abs(wrap(pose[2]-prior[2]))>.08):
                    raise FrameError('Pose innovation outside capture range')
            except FrameError:
                self.dropped+=1
                if self.age>40 or not self.nimage:raise
            else:
                if self.nimage:
                    self.point+=self.alpha*residual
                    c,s=math.cos(self.angle),math.sin(self.angle)
                    dx=c*residual[0]+s*residual[1]
                    dy=-s*residual[0]+c*residual[1]
                    self.vimu[0]+=self.beta*dx
                    self.vimu[1]+=self.beta*dy
                    if self.gamma:
                        # Short-horizon tilt correction from image innovations.
                        delta=np.array([-dy,dx,0.])*(self.gamma/9.81)
                        dq=np.array([1.,0.,0.,0.])
                        mj.mju_quatIntegrate(dq,delta,1.)
                        mj.mju_mulQuat(self.qimu,dq,self.qimu.copy())
                    self.angle=wrap(self.angle+.08*wrap(pose[2]-prior[2]))
                else:
                    self.point[:]=pose[:2]
                    self.angle=wrap(pose[2]-psi)
                self.measurements.append((t,*pose,*info,*prior,self.pan,self.tilt))
                self.nimage+=1
                self.age=0
        if not self.nimage or self.age>40:raise FrameError('Camera lost')
        return Frame(t,*self.point,wrap(psi+self.angle),vx,vy,pitch,rate[1],0)


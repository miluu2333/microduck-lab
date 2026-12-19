"""First bounded departure toward J1, from the live confirmed endpoint."""
import math

import mujoco as mj
import numpy as np

from balanced_stance import BalancedStance
from brake_controller import stop
from corridor_policy import wrap
from footprint_gaze import live_measure


def depart(cam,body,axis,yaw,mark,*,dropout=False,horizon=32,turn_lead=False,recenter=False,
           early_steer=False,early_steer_from=0.):
    desired=wrap(axis+math.pi)
    mark('return_begin',desired=desired,initial=yaw())
    def halt(event):
        brake=stop(body,'baseline')
        mark(event,**brake)
        return brake['result']=='held'
    initial_error=wrap(desired-yaw())
    lead=math.copysign(math.radians(5),initial_error) if turn_lead and abs(initial_error)>.4 else 0.
    def align(offset):
        for _ in range(430):
            error=wrap(desired+offset-yaw())
            if abs(error)<=.05:break
            s=body.tick('pose',0,math.copysign(min(.6,max(.3,1.5*abs(error))),error))
            if s['up']<.90 or not .07<s['z']<.18:
                halt('return_turn_stop')
                return 'return_turn_unstable'
        else:
            halt('return_turn_stop')
            return 'return_turn_timeout'
        return None if halt('return_turn_stop') else 'return_turn_hold_failed'
    reason=align(lead)
    if reason:return reason
    goal=np.deg2rad([20,75,0,0]);ref=body.d.qpos[cam.addr].copy()
    trim=np.zeros(4);support=BalancedStance(body,3,.05,0);walks=streak=0
    recoveries=0
    in_motion=False
    for _ in range(313+horizon):
        heading_error=wrap(desired-yaw())
        if abs(heading_error)>.22:
            halt('return_stop')
            return 'return_heading_guard'
        if recenter and in_motion and abs(heading_error)>.16:
            mark('return_prebrake',heading_error=heading_error,walks=walks)
            if not halt('return_stop'):return 'return_stop_failed'
            if recoveries>=2:return 'return_recenter_limit'
            recoveries+=1
            reason=align(0.)
            if reason:return reason
            ref=body.d.qpos[cam.addr].copy();trim.fill(0);support=BalancedStance(body,3,.05,0)
            in_motion=False;streak=0
            continue
        ready=np.max(abs(body.d.qpos[cam.addr]-goal))<np.deg2rad(5)
        if ready or in_motion:
            mj.mj_forward(body.m,body.d)
            obs=live_measure(cam)
            if dropout:obs=dict(state='unknown',cells=0,obstacle_pixels=0)
            mark('return_floor',**obs)
            if dropout or obs['state']=='blocked' or (in_motion and obs['state']!='clear'):
                halt('return_stop')
                return 'return_floor_'+obs['state']
            streak=streak+1 if obs['state']=='clear' else 0
        else:
            streak=0
        use_walk=streak>=3
        ref+=np.clip(goal-ref,-.014,.014)
        trim=np.clip(trim+.032*(ref-body.d.qpos[cam.addr]),-.32,.32)
        err=wrap(desired-yaw())
        s=body.tick('walk' if use_walk else 'pose',.12 if use_walk else 0,
                    float(np.clip(((10 if abs(err)>early_steer_from else 6) if early_steer and walks<24 else 6)*err,-.6,.6)) if use_walk else 0.,
                    head_targets=np.clip(ref+trim,*cam.limits.T),head_command=ref-body.zero[5:9],
                    stand_ref=None if use_walk else support.targets(),walking_gaze=use_walk)
        if use_walk:
            in_motion=True
            mark('return_walk',heading_error=err,wz=s['wz'],gyro_z=s['gyro_avg'][2],feet=s['feet'])
        walks+=int(use_walk)
        if s['up']<.90 or not .07<s['z']<.18:
            halt('return_stop')
            return 'return_unstable'
        if walks==horizon:
            return 'return_probe_complete' if halt('return_stop') else 'return_stop_failed'
    halt('return_stop')
    return 'return_floor_timeout'

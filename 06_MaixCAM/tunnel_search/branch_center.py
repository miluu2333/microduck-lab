"""Second branch segment following an actual stop and three-direction scan."""
import argparse
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from balanced_stance import BalancedStance
from branch_turn import branch
from corridor_policy import wrap
from footprint_gaze import live_measure
from footprint_leg import run
from side_scan import scan_stopped

REAIM_THRESHOLD=.05
REAIM_TICKS=60
REANCHOR_MIN=.05
REANCHOR_LIMIT=.20
REANCHOR_GAIN=1.
REALIGN_TICKS=80
REALIGN_TARGET=.05


def residual_offset(left,right,front):
    """Angle still needed to face the corridor axis, from the wall ranges alone."""
    return math.atan2((left-right)/2,max(.12,front-.36))


def needs_reaim(walks,ready,err,reaim):
    """Bounded standing realignment, only before the first step of a segment."""
    return bool(reaim and not walks and ready and abs(err)>REAIM_THRESHOLD)


def advance(d,cam,b,axis,yaw,mark,halt,*,steering=True,dropout=False,adaptive=False,startup=False,
            return_mode=False,horizon_cap=80,opening_ok=False,aim_override=None,home_endpoint=False,
            centering_limit=.36,replan_on_drift=False,reaim=False,reanchor=False,steer_gain=6.,turn_stop=.035,realign=False,realign_from=.16,realign_max=2,speed=.12):
    folder=d/'mid_scan';folder.mkdir()
    view=scan_stopped(folder,cam,b,front=True,heading=axis if return_mode else None)
    if dropout:view.update(front=None,valid=False)
    mark('mid_scan',**view)
    if not view['valid']:return 'mid_scan_unknown'
    left,right=view['ranges']
    paired=.45<left+right<1.1
    if not paired and not return_mode:return 'not_paired_walls'
    if not paired and not opening_ok:return 'opening_unconfirmed'
    if view['front']<.45:return 'near_end_unverified'
    if home_endpoint and not opening_ok and view['front']<.60:return 'near_end_unverified'
    horizon=max(12,min(80,int((view['front']-.40)/.005))) if adaptive else 80
    bias=float(np.clip(math.atan2((left-right)/2,.48),-centering_limit,centering_limit)) if steering else 0.
    if startup and adaptive:
        horizon=min(80,20+horizon)
        if steering:
            bias=float(np.clip(math.atan2((left-right)/2,max(.12,view['front']-.36)),-.62,.62))
    if return_mode:
        # Near J1 the side corridor is no longer bounded by two parallel walls.
        # Continue on the recorded axis instead of steering into the opening.
        if not paired:bias=0.
        if home_endpoint and opening_ok:horizon+=20
        horizon=min(horizon,horizon_cap)
    aim=wrap(axis+bias) if aim_override is None else aim_override
    ref=b.d.qpos[cam.addr].copy();trim=np.zeros(4)
    support=BalancedStance(b,3,.05,0);goal=np.deg2rad([20,75,0,0]);walks=good=0
    mark('mid_plan',bias=bias,aim=aim,horizon=horizon)
    # Turn before inspecting the floor; evidence from before a turn cannot authorize walking.
    origin=b.d.qpos[:2].copy()
    for i in range(240):
        err=wrap(aim-yaw())
        if abs(err)<turn_stop:break
        s=b.tick('pose',0.,math.copysign(min(.6,max(.35,1.6*abs(err))),err))
        if s['up']<.9 or not .07<s['z']<.18 or np.linalg.norm(b.d.qpos[:2]-origin)>.08:
            halt();return 'mid_turn_guard'
    else:halt();return 'mid_turn_timeout'
    if not halt():return 'mid_turn_stop_failed'
    if reanchor and hasattr(yaw,'rebase'):
        # The gyro integration is the only heading source; walls are an absolute
        # reference. Re-measure the residual angle after the turn and correct the
        # estimate, never the guard threshold.
        check=folder/'reanchor';check.mkdir(exist_ok=True)
        view2=scan_stopped(check,cam,b,front=True,heading=axis if return_mode else None)
        mark('mid_reanchor_scan',**view2)
        if view2['valid']:
            offset=residual_offset(*view2['ranges'],view2['front'])
            if abs(offset)>REANCHOR_MIN:
                if abs(offset)>REANCHOR_LIMIT:
                    halt();return 'mid_reanchor_offset'
                yaw.rebase(wrap(aim+REANCHOR_GAIN*offset))
                mark('mid_reanchor',offset=offset,gain=REANCHOR_GAIN)
    support=BalancedStance(b,3,.05,0);ref=b.d.qpos[cam.addr].copy();origin=b.d.qpos[:2].copy()
    drift_ticks=0
    reaimed=False
    realigns=0
    for i in range(420):
        mj.mj_forward(b.m,b.d);err=wrap(aim-yaw())
        if abs(err)>.22:halt();return 'mid_heading_guard'
        if replan_on_drift and walks>=20:
            drift_ticks=drift_ticks+1 if abs(err)>.15 else 0
            if drift_ticks>=3:
                mark('mid_replan',walks=walks,heading_error=err)
                return 'mid_rescan_requested' if halt() else 'mid_brake_failed'
        ready=np.max(abs(b.d.qpos[cam.addr]-goal))<np.deg2rad(5)
        if realign and walks>0 and abs(err)>realign_from:
            # Bounded in-segment realignment: brake, turn to the same aim, re-verify
            # the floor, continue the segment. The 0.22 guard stays untouched.
            if realigns>=realign_max:
                halt();return 'mid_realign_limit'
            realigns+=1
            mark('mid_realign',walks=walks,heading_error=err)
            if not halt():return 'mid_brake_failed'
            for _ in range(REALIGN_TICKS):
                err=wrap(aim-yaw())
                if abs(err)<=REALIGN_TARGET:break
                c=b.tick('pose',0.,math.copysign(min(.6,max(.35,1.6*abs(err))),err))
                if c['up']<.90 or not .07<c['z']<.18:halt();return 'mid_posture_guard'
            ref=b.d.qpos[cam.addr].copy();origin=b.d.qpos[:2].copy();good=0
            continue
        if needs_reaim(walks,ready,err,reaim) and not reaimed:
            # The trunk can swing while the head settles. Correct pose only,
            # then require fresh clear floor frames before any step.
            reaimed=True
            mark('mid_reaim',heading_error=err)
            for _ in range(REAIM_TICKS):
                err=wrap(aim-yaw())
                if abs(err)<=REAIM_THRESHOLD:break
                c=b.tick('pose',0.,math.copysign(min(.6,max(.35,1.6*abs(err))),err))
                if c['up']<.90 or not .07<c['z']<.18:halt();return 'mid_posture_guard'
            good=0
        if ready or walks:
            v=live_measure(cam);mark('mid_floor',**v)
            if v['state']=='blocked' or (walks and v['state']!='clear'):
                halt();return 'mid_floor_'+v['state']
            good=good+1 if v['state']=='clear' else 0
        else:good=0
        moving=good>=3
        ref+=np.clip(goal-ref,-.014,.014);trim=np.clip(trim+.032*(ref-b.d.qpos[cam.addr]),-.32,.32)
        wz=float(np.clip(steer_gain*err-.12*b.d.sensor('imu_ang_vel').data[2],-.6,.6)) if moving else 0.
        s=b.tick('walk' if moving else 'pose',speed if moving else 0.,wz,
                 head_command=ref-b.zero[5:9],head_targets=np.clip(ref+trim,*cam.limits.T),
                 stand_ref=None if moving else support.targets(),walking_gaze=moving)
        if moving and replan_on_drift:
            mark('mid_steer',heading_error=err,wz=wz,gyro_z=s['gyro_avg'][2])
        walks+=int(moving)
        if s['up']<.90 or not .07<s['z']<.18 or (not walks and np.linalg.norm(b.d.qpos[:2]-origin)>.08):
            halt();return 'mid_posture_guard'
        if walks==horizon:
            mark('mid_end',walks=walks)
            return 'mid_segment_complete' if halt() else 'mid_brake_failed'
    halt();return 'mid_floor_timeout'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--no-steer',action='store_true')
    p.add_argument('--dropout',action='store_true');a=p.parse_args()
    def continuation(d,c,b):
        return branch(d,c,b,horizon=140,yaw_gain=6,lead_deg=5,
                      after_probe=lambda *args:advance(*args,steering=not a.no_steer,dropout=a.dropout))
    result=run(a.out,'clear',scan_stride=80,recheck=True,resume_lower_mm=0,after_junction=continuation)
    raise SystemExit(0 if result==('mid_scan_unknown' if a.dropout else 'mid_segment_complete') else 2)

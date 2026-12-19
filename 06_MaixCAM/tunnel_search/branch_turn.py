"""Free-base turn from a confirmed J1. Branch ranking is not floor clearance."""
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from balanced_stance import BalancedStance
from brake_controller import stop
from corridor_policy import wrap
from footprint_gaze import live_measure
from footprint_leg import run
from side_scan import scan_stopped


def choose(pair):
    if len(pair)!=2 or not all(isinstance(v,(float,int)) and math.isfinite(v) and .02<v<4 for v in pair):
        return None
    # Known approach from S, left is W and right E. Prefer E for an exact tie (HEADINGS).
    k=int(pair[1]>=pair[0])
    return ('left','right')[k] if pair[k]>.9 else None


def standing_still(row):
    """Pose tick, no commanded rotation, upright: its gyro average is bias evidence."""
    return row.get('kind')=='pose' and not row.get('wz') and row.get('up',1.)>.9


def integrate_gyro(att,row,bias=None,scale=1.):
    gyro=np.asarray(row['gyro_avg']).copy()
    if bias:gyro[2]-=bias
    if scale!=1.:gyro[2]*=scale
    mj.mju_quatIntegrate(att,gyro,.02)


def apply_anchor(att,pending,blend):
    """Apply a queued heading correction, at most `blend` rad per call (0 = instantly)."""
    if not pending[0]:return att
    step=float(np.clip(pending[0],-blend,blend)) if blend>0 else float(pending[0])
    q=np.empty(4)
    mj.mju_mulQuat(q,np.array([math.cos(step/2),0.,0.,math.sin(step/2)]),att)
    pending[0]-=step
    return q


def branch(d,cam,b,*,fault=None,horizon=12,yaw_gain=3.,lead_deg=0,after_probe=None,zupt=False,gyro_scale=1.,anchor_blend=0.):
    rows=[];start=len(b.log);att=np.array([1.,0.,0.,0.]);processed=0;bias_sum=0.;bias_n=0;pending=np.zeros(1)
    def yaw():
        nonlocal processed,bias_sum,bias_n,att
        for row in b.log[processed:]:
            bias=None
            if zupt and standing_still(row):
                bias_sum+=np.asarray(row['gyro_avg'])[2];bias_n+=1
            if bias_n:bias=bias_sum/bias_n
            integrate_gyro(att,row,bias,gyro_scale)
        processed=len(b.log)
        att=apply_anchor(att,pending,anchor_blend)
        w,x,y,z=att
        return math.atan2(2*(w*z+x*y),1-2*(z*z+y*y))
    def rebase(angle):
        """Queue a re-anchor to an absolute heading; `anchor_blend` spreads it over ticks."""
        nonlocal pending
        pending[0]=wrap(angle-yaw())
    yaw.rebase=rebase
    def mark(event,**kw):rows.append(dict(event=event,tick=len(b.log),**kw))
    def finish(reason):
        mark('done',reason=reason)
        (d/'events.json').write_text(json.dumps(rows,indent=2));return reason
    def halt():
        h=stop(b,'baseline');mark('halt',**h);return h['result']=='held'
    folder=d/'rescan';folder.mkdir()
    view=scan_stopped(folder,cam,b);pair=view['ranges']
    if fault=='unknown_side':pair=[None,pair[1]]
    side=choose(pair) if view['valid'] else None
    mark('choice',ranges=pair,side=side,start=start,gyro_yaw=yaw())
    if side is None:return finish('no_branch_evidence')
    target=(1 if side=='left' else -1)*math.pi/2
    origin=b.d.qpos[:2].copy()
    turn_ref=target+math.copysign(math.radians(lead_deg),target)
    for i in range(450):
        err=wrap(turn_ref-yaw())
        if abs(err)<.018:break
        wz=math.copysign(min(.65,max(.35,1.6*abs(err))),err)
        s=b.tick('pose',0.,wz)
        if s['up']<.90 or not .07<s['z']<.18 or np.linalg.norm(b.d.qpos[:2]-origin)>.16:
            mark('turn_guard',error=err);halt();return finish('turn_guard')
    else:
        halt();return finish('turn_timeout')
    mark('turned',gyro_yaw=yaw(),target=target,turn_ref=turn_ref)
    if not halt():return finish('turn_stop_failed')
    if abs(wrap(target-yaw()))>.18:return finish('turn_hold_heading')
    support=BalancedStance(b,3,.05,0);goal=np.deg2rad([20,75,0,0]);ref=b.d.qpos[cam.addr].copy()
    trim=np.zeros(4);origin=b.d.qpos[:2].copy();streak=walks=0
    for i in range(308+horizon):
        mj.mj_forward(b.m,b.d);err=wrap(target-yaw())
        if abs(err)>.22:mark('heading_guard',walks=walks,err=err);halt();return finish('departure_heading')
        ready=np.max(abs(b.d.qpos[cam.addr]-goal))<np.deg2rad(5)
        use_walk=False
        if ready or walks:
            obs=live_measure(cam)
            if fault=='floor_dropout':obs=dict(state='unknown',cells=0,obstacle_pixels=0)
            mark('floor',**obs)
            if obs['state']=='blocked' or (walks and obs['state']!='clear') or fault=='floor_dropout':
                halt();return finish('floor_'+obs['state'])
            streak=streak+1 if obs['state']=='clear' else 0
            use_walk=streak>=3
        else:streak=0
        ref+=np.clip(goal-ref,-.014,.014);trim=np.clip(trim+.032*(ref-b.d.qpos[cam.addr]),-.32,.32)
        s=b.tick('walk' if use_walk else 'pose',.12 if use_walk else 0.,
                 float(np.clip(yaw_gain*err-.12*b.d.sensor('imu_ang_vel').data[2],-.6,.6)) if use_walk else 0.,
                 head_command=ref-b.zero[5:9],head_targets=np.clip(ref+trim,*cam.limits.T),
                 stand_ref=None if use_walk else support.targets(),walking_gaze=use_walk)
        walks+=int(use_walk)
        if s['up']<.90 or not .07<s['z']<.18 or (not walks and np.linalg.norm(b.d.qpos[:2]-origin)>.08):
            halt();return finish('departure_unstable')
        if walks==horizon:
            mark('short_departure',walks=walks)
            if not halt():return finish('departure_stop_failed')
            return finish(after_probe(d,cam,b,target,yaw,mark,halt) if after_probe else 'branch_probe_complete')
    halt();return finish('floor_timeout')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path)
    p.add_argument('--fault',choices=['unknown_side','floor_dropout']);p.add_argument('--horizon',type=int,choices=range(1,501),default=12,metavar='1..500')
    p.add_argument('--branch-barrier',action='store_true');p.add_argument('--yaw-gain',type=float,choices=(3.,6.),default=3.)
    p.add_argument('--lead-deg',type=int,choices=(0,5),default=0);a=p.parse_args()
    result=run(a.out,'branch_barrier' if a.branch_barrier else 'clear',scan_stride=80,recheck=True,resume_lower_mm=0,
               after_junction=lambda d,c,b:branch(d,c,b,fault=a.fault,horizon=a.horizon,yaw_gain=a.yaw_gain,lead_deg=a.lead_deg))
    expected={None:'branch_probe_complete','unknown_side':'no_branch_evidence','floor_dropout':'floor_unknown'}
    raise SystemExit(0 if result==('floor_blocked' if a.branch_barrier else expected[a.fault]) else 2)

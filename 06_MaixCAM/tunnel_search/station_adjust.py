"""Station micro-adjustment in simulation. No world XY in the motion decision."""
import argparse,json,math
from pathlib import Path
import cv2,numpy as np,mujoco as mj
from mount_bench import mounted_tag
from mounted_approach import trial
from scan_strategy import scan_live
from station_check import MODE
from brake_controller import stop
from station_alignment import TURN_TICKS

from ceiling_range import plane_center
from edge_gaze import corner_trim

def plate_heading(rvec,cam_xmat):
    """Absolute body heading from a plate pose: plates are axis-aligned, +x is world +x."""
    rot=np.diag([1.,-1.,-1.])@cv2.Rodrigues(np.asarray(rvec,dtype=float))[0]
    axis=rot@np.array([1.,0.,0.])
    body=np.asarray(cam_xmat,dtype=float).reshape(3,3)@axis
    return -math.atan2(float(body[1]),float(body[0]))


def localize(cam,b,img,*,horizontal=False,extra_scale=False):
    code,p=mounted_tag(img,close_view=True,extra_scale=extra_scale)
    if code is None:return None
    h,w=img.shape[:2];f=h/2/math.tan(math.radians(cam.m.cam_fovy[cam.cam]/2));K=np.array([[f,0,(w-1)/2],[0,f,(h-1)/2],[0,0,1.]])
    a=.081;obj=np.array([[-a,a,0],[a,a,0],[a,-a,0],[-a,-a,0]]);ok,r,t=cv2.solvePnP(obj,p.astype(float),K,None,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or t[2,0]<=0:return None
    pts,_=cv2.projectPoints(obj,r,t,K,None);err=float(np.max(np.linalg.norm(pts[:,0]-p,axis=1)))
    if not math.isfinite(err) or err>2:return None
    # Articulate a body-local copy at the origin, no base translation or yaw supplied.
    d=mj.MjData(b.m);d.qpos[:7]=[0,0,0,1,0,0,0];d.qpos[7:]=b.d.qpos[7:];mj.mj_forward(b.m,d)
    v=d.cam_xpos[cam.cam]+d.cam_xmat[cam.cam].reshape(3,3)@(t.ravel()*[1,-1,-1]);up=b.d.body('trunk_base').xmat.reshape(3,3)[2].copy();forward=np.array([1.,0,0])-up[0]*up;forward/=np.linalg.norm(forward);left=np.cross(up,forward)
    if horizontal:
        v=plane_center(p,K,d.cam_xmat[cam.cam].reshape(3,3)@np.diag([1,-1,-1]),d.cam_xpos[cam.cam],up)
        if v is None:return None
    return dict(code=code,forward=float(v@forward),left=float(v@left),error_px=err,
                heading=plate_heading(r,d.cam_xmat[cam.cam]))

def sequence(out,cam,b,code,fault='none',pulse=20,*,retry_views=(),support_odom=False,lean_recheck=False,align=False,initial_retry=False,verify_scale3=False,edge_scale3=False,short_scan=False,turn_ticks=TURN_TICKS,walk_budget=2,anchor=None,walk_extend=False,extend_range=.09):
    if align and not support_odom:
        raise ValueError('alignment needs current support odometry')
    if align:
        from station_alignment import plan,turn
        from corridor_policy import wrap
    log=[];out_file=out/'adjust.json'
    def record(event,**data):
        s=b.sample();log.append(dict(event=event,t=s['t'],audit_x=s['x'],audit_y=s['y'],**data));out_file.write_text(json.dumps(log,indent=2))
    if fault in ('lost','blank_plate'):
        for g in range(cam.m.ngeom):
            if (fault=='lost' and cam.m.geom(g).name=='plateS') or (cam.m.geom(g).name or '').startswith('tag0_'):cam.m.geom_group[g]=5
    turns=walks=0
    anchored=False
    for n in range(6 if align else 3):
        tracker=None
        if support_odom:
            from station_odometry import SupportTracker
            tracker=SupportTracker(b.m)
        folder=out/f'look{n}';folder.mkdir();s=b.sample();measures=[];confirmed=[];window=[];checks=0;verifying=False
        trimmed=edge_window=False
        def observe(v,img):
            nonlocal verifying,checks,trimmed,edge_window,anchored
            est=None
            extra=(verify_scale3 and v['view'].startswith('up_verify')) or (edge_scale3 and v['view'].startswith(('up_edge','up_verify_edge')))
            if v['view'].startswith('up') and v['near_sign']==code and v['reason']=='ready':
                est=localize(cam,b,img,extra_scale=extra)
                if est and est['code']==code:
                    measures.append(est);record('observation',**est)
                    if tracker:tracker.anchor(b,est)
                    if anchor is not None and not anchored and 'heading' in est:
                        # One absolute anchor per station: the plate is world-aligned.
                        anchor(est['heading']);anchored=True;record('heading_anchor',heading=est['heading'])
            if retry_views:
                record('view_sample',round=n,view=v['view'],tick=len(b.log),ready=v['reason'],
                       sign=v['sign'],near=v['near_sign'],joints_deg=np.rad2deg(b.d.qpos[cam.addr]).round(2).tolist(),
                       estimate=est)
            inside=bool(est and est['code']==code and math.hypot(est['forward'],est['left'])<=.065)
            if inside or verifying:
                if not verifying:edge_window=edge_scale3 and v['view'].startswith('up_edge')
                plane=localize(cam,b,img,horizontal=True,extra_scale=extra) if est else None
                radial=math.hypot(plane['forward'],plane['left']) if plane else None
                inside=radial is not None and radial<=.065
                why=('accepted' if inside else 'range_outside') if radial is not None else ('geometry_rejected' if est else 'no_confirmed_id')
                record('verify_sample',view=v['view'],reason=why,range_m=radial,decoded=v['sign'],near=v['near_sign'],extra_scale=extra)
                verifying=True;checks+=1
                if inside:window.append(b.d.time)
                else:window.clear()
                if window and len(window)>=6 and window[-1]-window[0]>=.999999:
                    confirmed.append(est);record('window_pass',begin=window[0],samples=len(window));return True
                if checks>=20 or v['reason']!='ready':return True
                next_view=f'up_verify_edge{checks}' if edge_window else f'up_verify{checks}'
                if edge_window and inside and not trimmed:
                    decoded,corners=mounted_tag(img,close_view=True,extra_scale=extra)
                    trim=corner_trim(corners,img.shape) if decoded==code else None
                    if trim is not None:
                        trimmed=True
                        record('corner_trim',pitch_delta=trim[0],yaw_delta=trim[1])
                        return ('center_corners',next_view,*trim)
                return ('recover' if not est else 'verify',next_view)
            if short_scan and est and est['code']==code:
                # The matched image is an odometry anchor, not permission to move.
                # Take a fresh settled floor frame before the unchanged motion gate.
                return ('floor_next',)
        views=list(retry_views) if n>0 or initial_retry else []
        views.extend([('ahead',20,20,0),('up',40,-43,0),('down',-20,25,0)])
        if lean_recheck and n>0:
            # The forward view neither authorizes movement nor confirms arrival.
            # Keep the up/down checks but avoid the extra sweep after a pulse.
            views=[view for view in views if view[0]!='ahead']
        rows=scan_live(folder,cam,b,MODE,s['x'],s['y'],s['heading'],views,retry_marker=True,on_view=observe,lateral_retry=True,edge_retry=True,on_tick=tracker.update if tracker else None,verify_scale3=verify_scale3,edge_scale3=edge_scale3)
        if verifying and not confirmed:return 'adjust_confirmation_lost'
        if not measures:return 'adjust_marker_missing'
        if confirmed:return 'visual_arrival'
        if rows[-1]['view']!='down' or rows[-1]['reason']!='ready':return 'adjust_floor_not_ready'
        clearance='unknown' if fault=='depth_dropout' else rows[-1]['clearance'];record('floor',state=clearance)
        if clearance!='clear':return 'adjust_floor_'+clearance
        e=measures[-1]
        if tracker:
            vec=tracker.estimate()
            if vec is None:return 'adjust_odometry_unknown'
            record('odometry',ticks=tracker.ticks,forward=float(vec[0]),left=float(vec[1]))
            e=dict(e,forward=float(vec[0]),left=float(vec[1]))
        dist=math.hypot(e['forward'],e['left']);record('decision',range_m=dist)
        if align:
            if n==5:return 'adjust_limit'
            amount=plan(e['forward'],e['left'])
            if amount is None:return 'adjust_out_of_cone'
            if amount:
                if turns>=2:return 'adjust_turn_limit'
                turns+=1
                record('turn_start',angle_deg=math.degrees(amount))
                trace=[]
                result=turn(b,amount,limit=turn_ticks,trace=trace)
                record('turn_trace',samples=trace)
                record('turn_stop',**result)
                if result['result']!='aligned' or result['brake']['result']!='held':
                    return 'adjust_turn_failed'
                continue  # Both tag and floor must be reacquired after rotation.
            if walks>=walk_budget:
                # One extra pulse only when the stop left the tag clearly out of window;
                # stations that converge under the normal budget never see this branch.
                if not (walk_extend and walks==walk_budget and dist>extend_range):return 'adjust_limit'
            walks+=1
            heading=wrap(b.sample()['heading']+math.atan2(e['left'],e['forward']))
        else:
            if n==2:return 'adjust_limit'
            if not .015<e['forward']<.22 or abs(e['left'])>.075:return 'adjust_out_of_cone'
        steer=float(np.clip(2*math.atan2(e['left'],e['forward']),-.5,.5))
        count=min(pulse,max(5,round((e['forward']-.02)/.004)))
        record('pulse',count=count,steer=steer)
        for _ in range(count):
            if align:
                steer=float(np.clip(3*wrap(heading-b.sample()['heading']),-.45,.45))
            st=b.tick('walk',.13,steer)
            if st['up']<.90 or not .07<st['z']<.18:
                if align:record('stopped',**stop(b,'baseline'))
                return 'adjust_unstable'
        audit=stop(b,'zero20');record('stopped',**audit)
        if audit['result']!='held':return 'adjust_stop_'+audit['result']
    raise AssertionError

def run(out,start,y,fault,pulse=20):return trial(out,'clear',start,y,brake_mode='zero20',after_settle=lambda o,c,b,k:sequence(o,c,b,k,fault,pulse))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--start',type=float,default=-.23);p.add_argument('--y',type=float,default=0);p.add_argument('--fault',choices=['none','lost','blank_plate','depth_dropout'],default='none');p.add_argument('--pulse',type=int,default=20);a=p.parse_args();r=run(a.out,a.start,a.y,a.fault,a.pulse);print(r['reason'],r['events'][-1])

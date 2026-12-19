"""Stopped-scan return cruise from a live B departure. Simulation only."""
import math

from brake_controller import stop
from branch_center import advance
from corridor_policy import wrap
from scan_strategy import scan_live
from station_adjust import localize, sequence
from station_alignment import TURN_TICKS
from station_check import MODE

VIEWS=(('up_far',26,-25,0),('up_far_left',26,-28,12),('up',35,-36,0),('up_leftward',36,-42,12),
       ('up_rightward',36,-42,-12),('up_steep',42,-47,0),
       ('up_left_wide',34,-41,25),('up_right_wide',34,-41,-25))
# Bridge the gap between the long-range scan and the overhead station scan.
TRACK_VIEWS=(('up_track',26,-35,0),('up_track_left',26,-35,15),
             ('up_track_right',26,-35,-15))


def acquire(folder,cam,body,expected,mark,*,near_hint=False,reverse_junction=False,near_only=False,lost_close=False,prior_close_s=None,endpoint_bearing=None,home_far_hint=True):
    """Find a geometrically consistent tag from a fresh stopped scan."""
    folder.mkdir()
    s=body.sample();candidate=None;recoveries=0
    def observe(row,img):
        nonlocal candidate,recoveries
        if row['reason']!='ready':return
        e=localize(cam,body,img,horizontal=True,extra_scale=lost_close)
        if e is None:
            if ((expected!='J1' or reverse_junction) and near_hint and recoveries<5 and
                (row['view']=='up_home_high' or row['view'].startswith('up_home_edge'))):
                recoveries+=1
                return ('recover',f'up_home_edge{recoveries}')
            return
        mark('return_marker',view=row['view'],expected=expected,**e)
        if e['code']!=expected:
            if e['code'] not in ('A','B') and math.hypot(e['forward'],e['left'])<=.22:
                candidate='conflict'
                return True
            return
        distance=math.hypot(e['forward'],e['left'])
        if near_only or lost_close:
            if row['near_sign']==expected and e['forward']>0 and distance<=.17:
                candidate='locked',e
                return True
            return
        # A decoded approach tag at 18 cm is not yet a usable overhead
        # station view. Keep the floor-guarded cruise in charge until closer.
        # A near-view ID can hand off to the guarded micro-adjuster, not
        # directly declare arrival. Tangential far sightings cannot use this.
        close_endpoint=(expected in ('A','B') and row['near_sign']==expected
                        and e['forward']>0 and distance<=.15)
        close_s=(expected=='S' and row['near_sign']=='S' and e['forward']>0 and
                 .10<distance<=.12)
        if close_s and prior_close_s is not None and abs(distance-prior_close_s)<=.003:
            mark('return_home_close_handoff',prior_m=prior_close_s,current_m=distance)
            candidate='locked',e
            return True
        if distance<=.10 or close_endpoint:
            candidate='locked',e
            return True
        if e['forward']>0 and distance<=.36:
            candidate='approach',dict(e,close_s_range=distance if close_s else None)
            return True
        if (reverse_junction or (expected=='S' and home_far_hint)) and e['forward']>0 and distance<=.45:
            candidate='scan_hint',None
    order=TRACK_VIEWS+VIEWS[2:]+VIEWS[:2] if near_hint else VIEWS[:5]
    if near_hint and (expected!='J1' or reverse_junction):
        order+=(('up_home_level',36,-32,0),('up_home_mid',30,-40,0),
                ('up_home_low',24,-40,0),('up_home_high',24,-48,0))
    if near_only:
        order=(('up_close_mid',32,-40,0),('up_close_low',30,-38,0),
               ('up_close_level',36,-32,0))+VIEWS[2:]
    if lost_close:
        order=(('up_lost_mid',30,-42,0),('up_lost_left',30,-42,12),
               ('up_lost_low',24,-48,0),('up_lost_low_left',24,-48,12))
        if endpoint_bearing is not None:
            side=max(-14.,min(14.,.4*math.degrees(endpoint_bearing)))
            # At overhead pitch, a small joint yaw already moves the tag
            # appreciably across the image. Try the less oblique view first.
            gentle=max(-6.,min(6.,side))
            order=(('up_lost_endpoint',22,-49,gentle),('up_lost_level',28,-43,gentle),
                   ('up_lost_axis',34,-37,gentle),('up_lost_pitch',22,-52,side))
    rows=scan_live(folder,cam,body,MODE,s['x'],s['y'],s['heading'],order,on_view=observe)
    if candidate=='conflict':return 'conflict',None
    if not all(r['reason']=='ready' for r in rows):return 'not_ready',None
    return candidate or ('not_near',None)


def reach_junction(folder,cam,body,axis,yaw,mark,*,fault=None,destination='J1',replan_on_drift=False,
                   home_far_hint=True,short_endpoint_scan=False,turn_ticks=TURN_TICKS,walk_budget=2,reaim=False,reanchor=False,steer_gain=6.,turn_stop=.035,realign=False,speed=.12,tag_anchor=False,tag_anchor_deadband=.08,cruise_cap=None,walk_extend=False):
    if destination not in ('J1','S','A','B'):raise ValueError('unknown return station')
    prefix='return_'+destination+'_'
    folder.mkdir()
    bearing=wrap(axis+math.pi)
    def halt():
        report=stop(body,'baseline')
        mark('return_cruise_stop',**report)
        return report['result']=='held'
    if (destination,fault) in (('J1','hide_return_j1'),('S','hide_home_s')):
        for i in range(body.m.ngeom):
            name=body.m.geom(i).name or ''
            if name=='plate'+destination or name.startswith('tag1_' if destination=='J1' else 'tag0_'):
                body.m.geom_group[i]=5
    seen=hint=False
    last_range=prior_close_s=None
    reverse_junction=destination=='J1' and axis>0
    for iteration in range(18 if reverse_junction else 12):
        mark('return_cruise_begin',number=iteration)
        lock,estimate=acquire(folder/f'look{iteration:02}',cam,body,destination,mark,
                              near_hint=seen or hint,reverse_junction=reverse_junction,
                              prior_close_s=prior_close_s,home_far_hint=home_far_hint)
        prior_close_s=estimate.get('close_s_range') if estimate and lock=='approach' else None
        hint=lock=='scan_hint'
        if hint:lock='not_near'  # changes next scan, never authorizes an opening
        recovered=False
        if replan_on_drift and destination=='J1' and seen and lock=='not_near' and not hint and last_range is not None and last_range<=.20:
            mark('return_lost_rescan',previous_range=last_range)
            lock,estimate=acquire(folder/f'lost{iteration:02}',cam,body,destination,mark,lost_close=True)
            if lock!='locked':return prefix+'lost_rescan_'+lock
            recovered=True
        range_now=math.hypot(estimate['forward'],estimate['left']) if estimate else None
        stalled=(reverse_junction and lock=='approach' and range_now<=.165 and
                 last_range is not None and abs(range_now-last_range)<.003)
        endpoint_stall=(destination in ('A','B') and lock=='approach' and range_now<=.165
                        and last_range is not None and abs(range_now-last_range)<.003)
        last_range=range_now
        if endpoint_stall:
            offset=math.atan2(estimate['left'],estimate['forward'])
            mark('return_endpoint_rescan',distance=range_now,bearing=offset)
            lock,estimate=acquire(folder/f'endpoint{iteration:02}',cam,body,destination,mark,
                                  lost_close=True,endpoint_bearing=offset)
            if lock!='locked':return prefix+'endpoint_rescan_'+lock
        if stalled:
            mark('return_stalled_rescan',distance=range_now)
            lock,estimate=acquire(folder/f'near{iteration:02}',cam,body,destination,mark,near_only=True)
            if lock!='locked':return prefix+'rescan_'+lock
        if lock=='locked':
            dest=folder/destination;dest.mkdir()
            retry=TRACK_VIEWS+VIEWS[2:]
            if destination!='J1' or stalled or recovered:
                angles=tuple(math.degrees(float(a)) for a in body.d.qpos[cam.addr][:3])
                retry=(('up_lock',*angles),)+retry
            anchor=None
            if tag_anchor and hasattr(yaw,'rebase'):
                def anchor(heading):
                    # Only correct a real disagreement; small deltas are the noise the
                    # existing constants were tuned around.
                    if abs(wrap(heading-yaw()))>tag_anchor_deadband:yaw.rebase(heading)
            status=sequence(dest,cam,body,destination,support_odom=True,lean_recheck=True,align=True,
                            pulse=17,retry_views=retry,initial_retry=True,verify_scale3=True,
                            short_scan=short_endpoint_scan and destination in ('A','B'),
                            turn_ticks=turn_ticks,walk_budget=walk_budget,anchor=anchor,walk_extend=walk_extend)
            mark('return_junction',station=destination,status=status)
            return prefix+('confirmed' if status=='visual_arrival' else status)
        if lock not in ('not_near','approach'):return prefix+lock
        if iteration>=12 and lock!='approach':return prefix+'limit'
        if seen and lock=='not_near':return prefix+'lost'
        seen=seen or lock=='approach'
        segment=folder/f'cruise{iteration:02}';segment.mkdir()
        def segment_mark(event,**values):
            mark('return_'+event,**values)
        distance=math.hypot(estimate['forward'],estimate['left']) if estimate else None
        # A stopped 20-tick pulse produced essentially zero net travel at
        # 18 cm in v5. Account for startup only with a fresh tag estimate;
        # the per-tick floor/heading guards still preempt this upper bound.
        cap=68 if distance is None else min(48,20+max(0,round((distance-.10)/.004)))
        if destination!='J1' and estimate:
            cap=min(64,36+max(0,round((distance-.10)/.004)))
        if cruise_cap:cap=min(cap,cruise_cap)
        aim=None
        if estimate:
            relative=math.atan2(estimate['left'],estimate['forward'])
            offset=wrap(yaw()+relative-bearing)
            aim=wrap(bearing+max(-.36,min(.36,offset)))
        status=advance(segment,cam,body,bearing,yaw,segment_mark,halt,adaptive=True,
                       return_mode=True,horizon_cap=cap,opening_ok=lock=='approach',
                       dropout=fault=='return_cruise_dropout',aim_override=aim,home_endpoint=destination!='J1',
                       replan_on_drift=replan_on_drift and iteration==0,
                       reaim=reaim and iteration==0,
                       reanchor=reanchor,
                       steer_gain=steer_gain,
                       turn_stop=turn_stop,realign=realign,speed=speed,
                       centering_limit=.14 if (destination in ('A','B') or
                                               (destination=='S' and iteration==0)) else .36)
        mark('return_cruise_end',number=iteration,status=status)
        if status=='mid_rescan_requested':continue
        if status!='mid_segment_complete':
            return prefix+'missing' if status in ('near_end_unverified','opening_unconfirmed') else 'return_'+status
    return prefix+'limit'

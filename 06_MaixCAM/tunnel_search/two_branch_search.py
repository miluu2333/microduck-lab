"""Two-branch search on a single live simulation. The fixture is not a policy input."""
import argparse
import math
from pathlib import Path

from branch_patrol import patrol
from branch_turn import branch
from endpoint_target import inspect
from footprint_leg import run
from return_probe import depart
from return_route import reach_junction
from station_alignment import TURN_TICKS


def decide(stations):
    if not stations or any(k not in ('A','B') or v not in ('target_found','target_not_seen_here')
                           for k,v in stations.items()):
        return 'incomplete'
    if 'target_found' in stations.values():
        return 'found_'+next(k for k,v in stations.items() if v=='target_found')
    if len(stations)==2:
        return 'not_seen_at_either'
    return 'inspect_'+('A' if 'B' in stations else 'B')


def search(d,cam,b,axis,yaw,mark,halt,*,recenter=False,early_steer=False,drift_rescan=False,
           adjust_turn_ticks=TURN_TICKS,adjust_walk_pulses=2,early_steer_return=False,return_reaim=False,mid_steer_gain=6.,return_reanchor=False,mid_turn_stop=.035,tag_anchor=False,anchor_blend=0.,tag_anchor_deadband=.08,cruise_cap=None,walk_extend=False,early_steer_from=0.,mid_realign=False,cruise_speed=.12):
    station='B' if axis<0 else 'A'
    first=patrol(d,cam,b,axis,yaw,mark,halt,startup=True,reframe=True,support_odom=True,
                 station_pulse=15,lean_recheck=True,align=True,target_check=True)
    if first not in (station+'_target_found',station+'_target_not_seen_here'):
        return 'incomplete_'+first
    visits={station:first[len(station)+1:]}
    def leg(key,depart_axis,destination,horizon):
        def log(event,**fields):mark(key+'_'+event,**fields)
        long_home=key=='home' and len(visits)==2
        after_second=len(visits)==2
        status=depart(cam,b,depart_axis,yaw,log,horizon=horizon,turn_lead=long_home,recenter=long_home and recenter,
                      early_steer=early_steer and (long_home or (early_steer_return and after_second)),early_steer_from=early_steer_from)
        if status!='return_probe_complete':return status
        return reach_junction(d/key,cam,b,depart_axis,yaw,log,destination=destination,
                              replan_on_drift=drift_rescan and key=='junction0',
                              home_far_hint=drift_rescan,
                              short_endpoint_scan=drift_rescan,turn_ticks=adjust_turn_ticks,realign=mid_realign,speed=cruise_speed,
                              walk_budget=adjust_walk_pulses,reaim=return_reaim,reanchor=return_reanchor,tag_anchor=tag_anchor,tag_anchor_deadband=tag_anchor_deadband,cruise_cap=cruise_cap,walk_extend=walk_extend,
                              steer_gain=mid_steer_gain,turn_stop=mid_turn_stop)
    for visit in range(2):
        status=leg('junction'+str(visit),axis,'J1',32)
        if status!='return_J1_confirmed':return 'incomplete_'+status
        action=decide(visits)
        mark('decision',visits=visits.copy(),action=action)
        if action.startswith('inspect_'):
            station=action[-1]
            status=leg('cross',axis,station,128)
            if status!='return_'+station+'_confirmed':return 'incomplete_'+status
            axis=-axis
            visits[station]=inspect(d/'cross'/station/'target',cam,b,axis)
            mark('target',code=station,status=visits[station])
            if decide(visits)=='incomplete':return 'incomplete_target_unknown'
        else:
            status=leg('home',0.,'S',128)
            return (action+'_home_confirmed' if status=='return_S_confirmed' else 'incomplete_'+status)
    return 'incomplete_visit_limit'


def trial(out,fixture,*,recenter=False,early_steer=False,start_yaw_deg=0.,east_delta=0.,drift_rescan=False,adjust_turn_ticks=TURN_TICKS,adjust_walk_pulses=2,early_steer_return=False,return_reaim=False,zupt=False,return_reanchor=False,gyro_scale=1.,mid_steer_gain=6.,mid_turn_stop=.035,tag_anchor=False,anchor_blend=0.,tag_anchor_deadband=.08,cruise_cap=None,walk_extend=False,early_steer_from=0.,mid_realign=False,cruise_speed=.12):
    def junction(d,c,b):
        return branch(d,c,b,horizon=140,yaw_gain=6,lead_deg=5,zupt=zupt,gyro_scale=gyro_scale,anchor_blend=anchor_blend,
                      after_probe=lambda *args:search(*args,recenter=recenter,early_steer=early_steer,drift_rescan=drift_rescan,adjust_turn_ticks=adjust_turn_ticks,mid_realign=mid_realign,cruise_speed=cruise_speed,adjust_walk_pulses=adjust_walk_pulses,early_steer_return=early_steer_return,return_reaim=return_reaim,return_reanchor=return_reanchor,mid_steer_gain=mid_steer_gain,mid_turn_stop=mid_turn_stop,tag_anchor=tag_anchor))
    return run(out,'clear',scan_stride=80,recheck=True,resume_lower_mm=0,after_junction=junction,
               target=None if fixture=='absent' else fixture,start_yaw_deg=start_yaw_deg,east_delta=east_delta)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--fixture',choices=['A','B','absent'],required=True)
    p.add_argument('--recenter',action='store_true',help='experimental early braking on the long home leg')
    p.add_argument('--early-steer',action='store_true',help='experimental gain for first 24 home walking ticks')
    p.add_argument('--drift-rescan',action='store_true',help='allow one early braked rescan on the first junction return')
    p.add_argument('--start-yaw-deg',type=float,default=0.)
    p.add_argument('--east-delta',type=float,default=0.,help='B branch extension in metres')
    p.add_argument('--adjust-turn-ticks',type=int,default=TURN_TICKS,
                   help='bounded station-adjust turn budget in ticks')
    p.add_argument('--adjust-walk-pulses',type=int,default=2,
                   help='bounded station-adjust approach pulse budget')
    p.add_argument('--early-steer-return',action='store_true',
                   help='apply the 24-tick steering gain to every return leg after the second station')
    p.add_argument('--return-reaim',action='store_true',
                   help='bounded standing realignment before the first step of a return segment')
    p.add_argument('--zupt',action='store_true',
                   help='estimate gyro yaw bias while standing still with no turn command')
    p.add_argument('--return-reanchor',action='store_true',
                   help='correct the gyro heading estimate with the wall ranges after each return turn')
    p.add_argument('--gyro-scale',type=float,default=1.,
                   help='calibrated multiplier on the integrated gyro yaw rate (1.0225 corrects the measured 0.978 scale)')
    p.add_argument('--mid-steer-gain',type=float,default=6.,
                   help='proportional gain on mid-cruise heading error (default 6)')
    p.add_argument('--cruise-speed',type=float,default=.12,
                   help='forward command used by return cruise walking ticks (default .12)')
    p.add_argument('--mid-realign',action='store_true',
                   help='bounded in-segment realignment when the heading error passes 0.16 rad')
    p.add_argument('--early-steer-from',type=float,default=0.,
                   help='apply the higher departure gain only while |heading error| exceeds this (rad); 0 = always')
    p.add_argument('--adjust-walk-extend',action='store_true',
                   help='allow one extra station pulse only when the stop left the tag beyond 12 cm')
    p.add_argument('--cruise-cap',type=int,default=0,
                   help='hard ceiling on walking ticks per return cruise segment (0 = keep the adaptive cap)')
    p.add_argument('--anchor-deadband',type=float,default=.08,
                   help='only anchor when the plate heading disagrees by more than this (rad)')
    p.add_argument('--anchor-blend',type=float,default=0.,
                   help='rad per tick used to blend a queued tag anchor (0 = instant step)')
    p.add_argument('--tag-anchor',action='store_true',
                   help='anchor the gyro heading to the plate pose at each return station confirm')
    p.add_argument('--mid-turn-stop',type=float,default=.035,
                   help='stop the pre-cruise turn this early and let the brake coast finish it')
    a=p.parse_args()
    expected='not_seen_at_either' if a.fixture=='absent' else 'found_'+a.fixture
    raise SystemExit(0 if trial(a.out,a.fixture,recenter=a.recenter,early_steer=a.early_steer,
                                start_yaw_deg=a.start_yaw_deg,east_delta=a.east_delta,drift_rescan=a.drift_rescan,
                                adjust_turn_ticks=a.adjust_turn_ticks,
                                adjust_walk_pulses=a.adjust_walk_pulses,
                                early_steer_return=a.early_steer_return,
                                return_reaim=a.return_reaim,
                                zupt=a.zupt,
                                return_reanchor=a.return_reanchor,
                                gyro_scale=a.gyro_scale,
                                mid_steer_gain=a.mid_steer_gain,
                                mid_turn_stop=a.mid_turn_stop,tag_anchor=a.tag_anchor,anchor_blend=a.anchor_blend,tag_anchor_deadband=a.anchor_deadband,cruise_cap=(a.cruise_cap or None),walk_extend=a.adjust_walk_extend,early_steer_from=a.early_steer_from,mid_realign=a.mid_realign,cruise_speed=a.cruise_speed)==expected+'_home_confirmed' else 2)

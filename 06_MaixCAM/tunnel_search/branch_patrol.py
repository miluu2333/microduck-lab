"""Bounded branch cruise and visual endpoint check on one continuous simulation."""
import argparse
import math
from pathlib import Path

from branch_center import advance
from branch_turn import branch
from footprint_leg import run
from station_adjust import sequence


def patrol(d,cam,b,axis,yaw,mark,halt,*,fault=None,startup=False,reframe=False,support_odom=False,station_pulse=20,lean_recheck=False,align=False,target_check=False,return_probe=False,return_j1=False,return_home=False):
    # This fixture maps right to B and left to A. The marker must still confirm it.
    code='B' if axis<0 else 'A'
    for n in range(6):
        segment=d/f'patrol{n}';segment.mkdir()
        mark('segment_start',number=n)
        status=advance(segment,cam,b,axis,yaw,mark,halt,dropout=fault=='second_scan_unknown' and n==1,adaptive=True,startup=startup)
        mark('segment_end',number=n,status=status)
        if status=='mid_segment_complete':
            if n<5 or not (align and target_check):continue
            mark('budget_station_check',code=code)
        elif status!='near_end_unverified':return status
        station=d/code;station.mkdir()
        if fault=='hide_plate':
            ident=3 if code=='B' else 2
            for i in range(b.m.ngeom):
                name=b.m.geom(i).name or ''
                if name=='plate'+code or name.startswith(f'tag{ident}_'):b.m.geom_group[i]=5
        views=[('up_reframe1',32,-44,15),('up_reframe2',38,-36,15)] if reframe and code=='B' else []
        station_fault='depth_dropout' if fault=='station_depth_dropout' else 'none'
        result=sequence(station,cam,b,code,station_fault,pulse=station_pulse,retry_views=views,
                        support_odom=support_odom,lean_recheck=lean_recheck,align=align,
                        edge_scale3=status=='mid_segment_complete' and code=='B')
        mark('endpoint',code=code,status=result)
        if target_check and result=='visual_arrival':
            from endpoint_target import inspect
            result=inspect(station/'target',cam,b,math.copysign(math.pi/2,axis))
            mark('target',code=code,status=result)
        if (return_probe or return_j1) and result in ('visual_arrival','target_found','target_not_seen_here'):
            from return_probe import depart
            result=depart(cam,b,axis,yaw,mark,dropout=fault=='return_depth_dropout')
            if return_j1 and result=='return_probe_complete':
                from return_route import reach_junction
                result=reach_junction(station/'return_route',cam,b,axis,yaw,mark,fault=fault)
                if return_home and result=='return_J1_confirmed':
                    # Main corridor outbound reference is zero in this gyro frame.
                    # A different event namespace keeps the two legs auditable.
                    def home_mark(event,**values):mark('home_'+event,**values)
                    result=depart(cam,b,0.,yaw,home_mark,dropout=fault=='home_depth_dropout',horizon=128)
                    if result=='return_probe_complete':
                        result=reach_junction(station/'home_route',cam,b,0.,yaw,home_mark,
                                              fault=fault,destination='S')
        return code+'_'+result
    return 'patrol_limit'


def trial(out,*,fault=None,startup=False,reframe=False,support_odom=False,station_pulse=20,lean_recheck=False,align=False,target_case=None,return_probe=False,return_j1=False,return_home=False):
    return_j1=return_j1 or return_home
    if not 5<=station_pulse<=20:
        raise ValueError('station pulse must be between 5 and 20 ticks')
    if align and not support_odom:
        raise ValueError('alignment needs --support-odom')
    def junction(d,c,b):
        return branch(d,c,b,horizon=140,yaw_gain=6,lead_deg=5,
                      after_probe=lambda *args:patrol(*args,fault=fault,startup=startup,reframe=reframe,support_odom=support_odom,
                                                     station_pulse=station_pulse,lean_recheck=lean_recheck,align=align,
                                                     target_check=target_case is not None,return_probe=return_probe,return_j1=return_j1,return_home=return_home))
    return run(out,'clear',scan_stride=80,recheck=True,resume_lower_mm=0,after_junction=junction,
               target='B' if target_case=='present' else None)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path)
    p.add_argument('--fault',choices=['second_scan_unknown','hide_plate','station_depth_dropout','return_depth_dropout',
                                     'hide_return_j1','return_cruise_dropout','hide_home_s','home_depth_dropout'])
    p.add_argument('--startup',action='store_true');p.add_argument('--reframe',action='store_true')
    p.add_argument('--support-odom',action='store_true');p.add_argument('--station-pulse',type=int,choices=range(5,21),default=20)
    p.add_argument('--lean-recheck',action='store_true');p.add_argument('--align',action='store_true')
    p.add_argument('--target-case',choices=['present','absent']);p.add_argument('--return-probe',action='store_true')
    p.add_argument('--return-home',action='store_true');p.add_argument('--return-j1',action='store_true');a=p.parse_args()
    if a.return_home:a.return_j1=True
    if a.fault in ('hide_home_s','home_depth_dropout') and not a.return_home:p.error('home faults require --return-home')
    if a.align and not a.support_odom:p.error('--align requires --support-odom')
    if a.fault=='return_depth_dropout' and not (a.return_probe or a.return_j1):p.error('return dropout requires --return-probe or --return-j1')
    if a.fault in ('hide_return_j1','return_cruise_dropout') and not a.return_j1:p.error('return cruise faults require --return-j1')
    result=trial(a.out,fault=a.fault,startup=a.startup,reframe=a.reframe,support_odom=a.support_odom,
                 station_pulse=a.station_pulse,lean_recheck=a.lean_recheck,align=a.align,target_case=a.target_case,
                 return_probe=a.return_probe,return_j1=a.return_j1,return_home=a.return_home)
    expected={None:'B_visual_arrival','second_scan_unknown':'mid_scan_unknown','hide_plate':'B_adjust_marker_missing',
              'station_depth_dropout':'B_adjust_floor_unknown','return_depth_dropout':'B_return_floor_unknown',
              'hide_return_j1':'B_return_J1_missing','return_cruise_dropout':'B_return_mid_scan_unknown','hide_home_s':'B_return_S_missing',
              'home_depth_dropout':'B_return_floor_unknown'}
    normal={'present':'B_target_found','absent':'B_target_not_seen_here',None:'B_visual_arrival'}
    want=expected[a.fault] if a.fault else ('B_return_S_confirmed' if a.return_home else 'B_return_J1_confirmed' if a.return_j1 else
                                           'B_return_probe_complete' if a.return_probe else normal[a.target_case])
    raise SystemExit(0 if result==want else 2)

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from return_route import acquire, reach_junction
from station_adjust import sequence


class StationHandoff(unittest.TestCase):
    def test_reverse_scan_hint_never_returns_motion_estimate(self):
        body=Mock()
        body.sample.return_value={'x':0.,'y':0.,'heading':0.}
        row={'reason':'ready','near_sign':None,'view':'up_far'}
        for reverse,timeout,expected in [(True,False,'scan_hint'),(False,False,'not_near'),
                                         (True,True,'not_ready')]:
            def scan(*args,on_view):
                on_view(row,None)
                return [row,dict(row,reason='timeout')] if timeout else [row]
            with tempfile.TemporaryDirectory() as tmp, patch('return_route.scan_live',side_effect=scan), \
                    patch('return_route.localize',return_value=dict(code='J1',forward=.3645,left=0.)):
                self.assertEqual(acquire(Path(tmp)/'scan',Mock(),body,'J1',Mock(),
                                         reverse_junction=reverse),(expected,None))

    def observe(self, expected='A', near='A', distance=.125, forward=True, ready=True,near_only=False):
        body=Mock()
        body.sample.return_value={'x':0.,'y':0.,'heading':0.}
        row={'reason':'ready' if ready else 'timeout','near_sign':near,'view':'up'}
        def scan(*args,on_view):
            on_view(row,None)
            return [row]
        estimate={'code':expected,'forward':distance if forward else -distance,'left':0.}
        with tempfile.TemporaryDirectory() as tmp, patch('return_route.scan_live',side_effect=scan), \
                patch('return_route.localize',return_value=estimate):
            return acquire(Path(tmp)/'scan',Mock(),body,expected,Mock(),near_only=near_only)[0]

    def test_stationary_rescan_needs_new_close_id(self):
        for near,distance,expected in [(None,.08,'not_near'),('B',.12,'not_near'),
                                       ('J1',.171,'not_near'),('J1',.155,'locked')]:
            with self.subTest(near=near,distance=distance):
                self.assertEqual(self.observe('J1',near,distance,near_only=True),expected)

    def test_matching_endpoint_can_handoff(self):
        self.assertEqual(self.observe(),'locked')

    def test_near_id_required_in_extension(self):
        for near in (None,'B'):
            self.assertEqual(self.observe(near=near),'approach')

    def test_extended_radius_not_global(self):
        self.assertEqual(self.observe(expected='J1',near='J1'),'approach')
        self.assertEqual(self.observe(expected='S',near='S'),'approach')

    def test_bounds_and_readiness(self):
        self.assertEqual(self.observe(distance=.151),'approach')
        self.assertEqual(self.observe(forward=False),'not_near')
        self.assertEqual(self.observe(ready=False),'not_ready')

    def test_endpoint_rescan_accepts_only_fresh_ready_matching_geometry(self):
        body=Mock()
        body.sample.return_value={'x':0.,'y':0.,'heading':0.}
        for near,code,forward,reason,want in [
                ('A','A',.155,'ready','locked'), (None,'A',.155,'ready','not_near'),
                ('A','B',.155,'ready','not_near'), ('A','A',.171,'ready','not_near'),
                ('A','A',-.12,'ready','not_near'), ('A','A',.155,'timeout','not_ready')]:
            with self.subTest(near=near,code=code,forward=forward,reason=reason):
                def scan(*args,on_view):
                    views=args[7]
                    self.assertEqual(len(views),4)
                    self.assertEqual(views[0][-1],6.)
                    self.assertEqual(views[-1][-1],14.)
                    row=dict(reason=reason,near_sign=near,view=views[0][0])
                    self.assertEqual(bool(on_view(row,None)),want=='locked')
                    return [row]
                with tempfile.TemporaryDirectory() as tmp, patch('return_route.scan_live',side_effect=scan), \
                        patch('return_route.localize',return_value=dict(code=code,forward=forward,left=0.)) as locate:
                    status,_=acquire(Path(tmp)/'scan',Mock(),body,'A',Mock(),lost_close=True,
                                     endpoint_bearing=math.radians(50))
                    self.assertEqual(status,want)
                    if reason=='ready':
                        locate.assert_called_once_with(unittest.mock.ANY,body,None,horizontal=True,extra_scale=True)
                    else:
                        locate.assert_not_called()

    def test_endpoint_stall_rescan_failure_stops_before_walking_or_adjusting_again(self):
        reading=dict(code='A',forward=.14,left=.064)
        with tempfile.TemporaryDirectory() as tmp, \
                patch('return_route.acquire',side_effect=[('approach',reading),('approach',reading),
                                                         ('not_near',None)]) as scan, \
                patch('return_route.advance',return_value='mid_segment_complete') as advance, \
                patch('return_route.sequence') as adjust:
            status=reach_junction(Path(tmp)/'cross',Mock(),Mock(),0.,lambda: math.pi,Mock(),
                                  destination='A')
        self.assertEqual(status,'return_A_endpoint_rescan_not_near')
        self.assertEqual(scan.call_count,3)
        self.assertTrue(scan.call_args.kwargs['lost_close'])
        self.assertAlmostEqual(scan.call_args.kwargs['endpoint_bearing'],math.atan2(.064,.14))
        advance.assert_called_once()
        adjust.assert_not_called()

    def test_far_home_tag_can_change_scan_order_but_not_authorize_motion(self):
        body=Mock()
        body.sample.return_value={'x':0.,'y':0.,'heading':0.}
        row=dict(reason='ready',near_sign=None,view='up_far')

        def scan(*args,on_view):
            self.assertIsNone(on_view(row,None))
            return [row]

        for enabled,want in [(False,'not_near'),(True,'scan_hint')]:
            with tempfile.TemporaryDirectory() as tmp, patch('return_route.scan_live',side_effect=scan), \
                    patch('return_route.localize',return_value=dict(code='S',forward=.4,left=0.)):
                self.assertEqual(acquire(Path(tmp)/'scan',Mock(),body,'S',Mock(),home_far_hint=enabled),
                                 (want,None))

    def test_short_station_scan_does_not_authorize_motion_without_clear_ready_floor(self):
        tag=dict(reason='ready',near_sign='A',view='up_lock')
        est=dict(code='A',forward=.15,left=0.,error_px=.1)
        for status,clearance,want in [
                ('ready','blocked','adjust_floor_blocked'),
                ('ready','unknown','adjust_floor_unknown'),
                ('timeout','clear','adjust_floor_not_ready')]:
            with self.subTest(status=status,clearance=clearance):
                body=Mock()
                body.sample.return_value={'x':0.,'y':0.,'heading':0.,'t':0.}

                def scan(*args,on_view,**kwargs):
                    self.assertEqual(on_view(tag,None),('floor_next',))
                    return [tag,dict(view='down',reason=status,clearance=clearance)]

                with tempfile.TemporaryDirectory() as tmp, patch('station_adjust.scan_live',side_effect=scan), \
                        patch('station_adjust.localize',return_value=est):
                    self.assertEqual(sequence(Path(tmp),Mock(),body,'A',short_scan=True),want)
                body.tick.assert_not_called()

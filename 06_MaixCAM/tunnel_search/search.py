"""Mission logic sees only Field observations. Does not read the world graph."""
from pathlib import Path
import sys
from contracts import HEADINGS, opposite

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device' / 'microduck_app'))
from track_vision import red_center


class Search:
    def __init__(self, field, *, step_limit=220, leg_limit=40, scan_interval=10, cancelled=lambda: False):
        self.field = field
        self.step_limit, self.leg_limit, self.scan_interval = step_limit, leg_limit, scan_interval
        if min(step_limit, leg_limit, scan_interval) < 1:
            raise ValueError('positive limits required')
        self.cancelled = cancelled
        self.log = []
        self.route = [(0., 0.)]
        self.nodes = {}
        self.checked = []
        self.partial = []
        self.last_depth_seq = -1
        self.last_rgb_seq = -1
        self.evidence = None
        self.steps = 0

    def event(self, kind, **info):
        self.log.append(dict(event=kind, step=self.steps, **info))

    def check_target(self, *, where):
        # Two independent frames; a missing frame can never certify a negative scan.
        positives = []
        valid = 0
        for _ in range(2):
            f = self.field.frame()
            if f is None or f.seq <= self.last_rgb_seq or not 0 <= f.age_s <= .4:
                continue
            self.last_rgb_seq = f.seq
            if f.w < 4 or f.h < 4 or len(f.rgb) != f.w * f.h * 3:
                continue
            # A fresh packet is not necessarily a usable image. Conservative
            # simulation exposure gate; thresholds need camera calibration.
            pixels = f.rgb[1::3]
            if sum(12 <= g <= 245 for g in pixels) < len(pixels) * .10:
                continue
            valid += 1
            if red_center(f.rgb, f.w, f.h) is not None:
                positives.append(f)
        verdict = 'found' if len(positives) == 2 else 'checked' if valid == 2 and not positives else 'unknown'
        self.event('rgb', where=where, verdict=verdict)
        if verdict == 'found':
            self.evidence = positives[-1]
        return verdict

    def travel(self, port, phase):
        self.event('depart', port=port, phase=phase)
        for i in range(self.leg_limit):
            if self.cancelled():
                return 'cancelled'
            if self.steps >= self.step_limit:
                return 'step_budget'
            depth = self.field.next_depth(port)
            if depth.seq <= self.last_depth_seq:
                return 'depth_replayed'
            self.last_depth_seq = depth.seq
            if (state := depth.state()) != 'clear':
                return 'depth_' + state
            if self.cancelled():
                return 'cancelled'
            ack = self.field.advance_one(port, depth.seq)
            if not ack.moved:
                return 'cancelled' if self.cancelled() else 'motion_refused'
            self.steps += 1
            self.route.append((ack.x_m, ack.y_m))
            if ack.arrived:
                return 'arrived'
            if (i + 1) % self.scan_interval == 0:
                self.field.stop()
                self.event('periodic_scan', phase=phase)
                verdict = self.check_target(where='between_markers')
                if verdict == 'found':
                    return verdict
                if verdict == 'unknown':
                    self.partial.append('rgb_unknown_between_markers')
        return 'leg_budget'

    def run(self):
        try:
            status, reason = self.explore()
        finally:
            self.field.stop()
        self.event('stop', status=status, reason=reason)
        return dict(status=status, reason=reason, steps=self.steps, checked=self.checked,
                    unresolved=self.partial, topology=self.nodes, route=self.route, events=self.log)

    def explore(self):
        stack = []
        incoming = None
        expected = None
        while True:
            self.field.stop()
            if self.cancelled():
                return 'cancelled', 'operator_stop'
            station = self.field.scan()
            key = station.marker
            if not key or (expected is not None and key != expected):
                return 'incomplete', 'marker_unverified'
            if expected is None:
                if key in self.nodes:
                    return 'incomplete', 'loop_or_duplicate_marker'
                unknown = sorted(set(HEADINGS) - set(station.exits))
                states = {p: station.exits[p].state() if p in station.exits else 'unknown' for p in HEADINGS}
                unknown += [p for p in station.exits if p not in HEADINGS]
                if unknown:
                    self.partial.append(f'{key}:scan_schema')
                pending = sorted((p for p in HEADINGS if p != incoming and states[p] == 'clear'),
                                 key=lambda p: (-station.exits[p].clearance_m, HEADINGS.index(p)))
                for p in HEADINGS:
                    if p != incoming and states[p] == 'unknown':
                        self.partial.append(f'{key}:{p}:unknown_exit')
                self.nodes[key] = {p: ('unexplored' if p in pending else 'return' if p == incoming else states[p]) for p in HEADINGS}
                stack.append((key, incoming, pending))
                self.event('station', marker=key, station_type=('junction' if len(pending)>1 else 'corridor' if pending else 'end'),
                           choices=pending.copy())
                verdict = self.check_target(where=key)
                if verdict == 'found':
                    return 'found', key
                if verdict == 'checked':
                    self.checked.append(key)
                else:
                    self.partial.append(f'{key}:rgb_unknown')
            else:
                self.event('backtracked', marker=key)
            expected = None
            _, back, pending = stack[-1]
            if pending:
                port = pending.pop(0)
                self.nodes[key][port] = 'exploring'
                outcome = self.travel(port, 'outbound')
                if outcome == 'arrived':
                    self.nodes[key][port] = 'traversed'
                    incoming = opposite(port)
                    continue
            elif back is not None:
                stack.pop()
                expected = stack[-1][0]
                outcome = self.travel(back, 'return')
                if outcome == 'arrived':
                    continue
            else:
                return ('incomplete', 'unresolved_observations') if self.partial else ('not_found', 'observed_scope_complete')
            if outcome == 'found':
                return 'found', 'between_markers'
            if outcome == 'cancelled':
                return 'cancelled', 'operator_stop'
            return 'incomplete', outcome

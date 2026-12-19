"""Deterministic fixture field; map truth lives here, never in the planner."""
from depth_frame import assess
from sim_depth import C, scene
from contracts import Ack, Frame, HEADINGS, Reading, Station

GRAPH = {
    'S': {'N': ('J1', 12)},
    'J1': {'S': ('S', 12), 'W': ('A', 13), 'E': ('B', 11)},
    'A': {'E': ('J1', 13)},
    'B': {'W': ('J1', 11)},
}
DELTAS = {'N': (0., .1), 'S': (0., -.1), 'E': (.1, 0.), 'W': (-.1, 0.)}
SCENARIOS = ('target', 'absent', 'depth_lost', 'depth_replayed', 'blocked', 'bad_marker', 'rgb_lost', 'rgb_transient', 'dark_rgb', 'cancel')


class SimField:
    def __init__(self, scenario='target'):
        self.scenario = scenario
        self.node = 'S'
        self.motion = None
        self.steps = self.dseq = self.fseq = self.stops = 0
        self.x = self.y = 0.
        self.last = None
        self.at_junction = 0
        self.depth_frames = {name: scene(**args) for name,args in {
            "floor": {}, "dropout": {"dropout": True}, "obstacle": {"wall": True},
        }.items()}

    def scan(self):
        assert self.motion is None
        if self.node == 'J1':
            self.at_junction += 1
        marker = 'J?' if self.node == 'J1' and self.at_junction >= 2 and self.scenario == 'bad_marker' else self.node
        exits = GRAPH[self.node]
        return Station(marker, {p: Reading(self.dseq, 0, True, True, .65 if p in exits else 0.,
                                           exits[p][1] * .1 if p in exits else 0.) for p in HEADINGS})

    def next_depth(self, port):
        if self.scenario != 'depth_replayed' or self.steps != 4:
            self.dseq += 1
        case = {'depth_lost': 'dropout', 'blocked': 'obstacle'}.get(self.scenario, 'floor') if self.steps == 4 else 'floor'
        self.last = (port, assess(self.depth_frames[case], C, self.dseq, 0.))
        return self.last[1]

    def advance_one(self, port, depth_seq):
        last, self.last = self.last, None
        if last is None or last[0] != port or last[1].seq != depth_seq or last[1].state() != 'clear':
            return Ack(False, False, self.x, self.y)
        if self.motion is None:
            if port not in GRAPH[self.node]:
                return Ack(False, False, self.x, self.y)
            self.motion = (port, *GRAPH[self.node][port])
        direction, end, left = self.motion
        assert direction == port
        dx, dy = DELTAS[port]
        self.x += dx
        self.y += dy
        self.steps += 1
        self.motion = (port, end, left-1) if left > 1 else None
        if self.motion is None:
            self.node = end
        return Ack(True, self.motion is None, self.x, self.y)

    def frame(self):
        self.fseq += 1
        if self.scenario == 'rgb_lost' and self.node == 'B':
            return None
        red = self.motion is None and self.node == 'B' and (self.scenario == 'target' or
              (self.scenario == 'rgb_transient' and self.fseq % 2 == 0))
        w, h = 64, 48
        rgb = bytearray(bytes((22, 24, 21)) * (w*h))
        if self.node == 'B' and self.scenario == 'dark_rgb':
            rgb = bytes(w*h*3)
        if red:
            for y in range(10, 26):
                start = (y*w+27)*3
                rgb[start:start+48] = bytes((245, 24, 26))*16
        return Frame(self.fseq, 0., w, h, bytes(rgb))

    def stop(self):
        self.last = None
        self.stops += 1

"""Sensor-domain relative location. No model input, bias, rate of drift or ground truth."""
from collections import deque
from dataclasses import dataclass
from math import fsum, isfinite
from local_home import Fix

@dataclass(frozen=True)
class Packet:
    seq: int
    capture_s: float
    arrival_s: float
    x_m: float
    y_m: float


class MissingAnchor(RuntimeError):
    pass


class RelativeFix:
    """Combine received, recent fixed-marker observations with each new body fix."""
    WINDOW=8
    LIMIT=.140
    OLDEST=.500
    def __init__(self):
        self.recent=deque(maxlen=self.WINDOW)
        self.t=None

    def receive(self,packet,now):
        if not all(map(isfinite,(packet.capture_s,packet.arrival_s,packet.x_m,packet.y_m,now))):
            raise MissingAnchor('invalid_packet')
        if packet.capture_s>packet.arrival_s or packet.arrival_s>now+1e-8:
            raise MissingAnchor('future_packet')
        if self.recent and (packet.capture_s<=self.recent[-1].capture_s or packet.seq<=self.recent[-1].seq):
            raise MissingAnchor('out_of_order')
        self.recent.append(packet)

    def relative(self,body):
        body.checked()
        if self.t is not None and body.t<=self.t:
            raise MissingAnchor('body_clock')
        self.t=body.t
        window=self.recent
        if len(window)<self.WINDOW:
            raise MissingAnchor('incomplete_anchor')
        if body.t-window[-1].capture_s>self.LIMIT+1e-8:
            raise MissingAnchor('anchor_timeout')
        if body.t-window[0].capture_s>self.OLDEST+1e-8:
            raise MissingAnchor('insufficient_recent_anchor')
        x=fsum(row.x_m for row in window)/len(window)
        y=fsum(row.y_m for row in window)/len(window)
        return Fix(body.t,body.x-x,body.y-y,body.yaw_rad,body.forward_m_s).checked()


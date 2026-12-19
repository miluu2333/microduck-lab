"""Offline synthetic external localization; entirely outside the motion controller."""
from dataclasses import dataclass,asdict
from sensor import SimulationSetup, PositionSource
from anchor import Packet, RelativeFix, MissingAnchor

CASES=('tracked','uncorrected','occluded')

@dataclass(frozen=True)
class Environment:
    form: str
    case: str
    body_seed: int
    anchor_seed: int
    body_sigma_mm: float=.35
    anchor_sigma_mm: float=.50
    offset_mm: tuple=(8.,0.)
    common_drift_mm_s: tuple=(.10,-.08)
    marker_world_m: tuple=(.32,-.042)
    interval_ms: int=50
    delay_ms: int=60
    first_capture_ms: int=-3000

def condition(form,case):
    if form not in ('walk','roll') or case not in CASES:
        raise ValueError((form,case))
    i=int(form=='roll')
    return Environment(form,case,67173+i,83057+i)

class Instrument:
    def __init__(self,cfg):
        self.cfg=cfg
        self.body=PositionSource(SimulationSetup(cfg.offset_mm,cfg.common_drift_mm_s,
                                                 cfg.body_sigma_mm,cfg.body_seed,None))
        self.anchor=PositionSource(SimulationSetup(cfg.offset_mm,cfg.common_drift_mm_s,
                                                   cfg.anchor_sigma_mm,cfg.anchor_seed,None))
        self.filter=RelativeFix()
        self.packets=[]
        self.measurements=[]
        self.drop_at=None

    def pump(self,t):
        # Synthesize each packet only after its nominal transport delay elapsed.
        cfg=self.cfg
        while True:
            seq=len(self.packets)
            ms=cfg.first_capture_ms+seq*cfg.interval_ms
            sent=ms/1000.
            arrival=(ms+cfg.delay_ms)/1000.
            if arrival>t+1e-8:
                return
            missed=self.drop_at is not None and sent>=self.drop_at-1e-8
            raw=dict(seq=seq,capture_s=sent,due_s=arrival,received=int(not missed),x_m='',y_m='')
            if not missed:
                p=self.anchor.observe(sent,*cfg.marker_world_m,0.,0.)
                raw.update(x_m=p.x,y_m=p.y)
                self.filter.receive(Packet(seq,sent,arrival,p.x,p.y),t)
            self.packets.append(raw)

    def measurement(self,body):
        self.pump(body.t)
        recent=self.filter.recent
        row=dict(time_s=body.t,raw_x_m=body.x,raw_y_m=body.y,
                 yaw_rad=body.yaw_rad,forward_m_s=body.forward_m_s,
                 used=int(self.cfg.case!='uncorrected'),latest_id=recent[-1].seq,
                 age_ms=1000*(body.t-recent[-1].capture_s),
                 status='ok',x_m='',y_m='')
        self.measurements.append(row)
        try:
            result=self.filter.relative(body) if row['used'] else body
        except MissingAnchor as exc:
            row['status']=str(exc)
            raise
        row.update(x_m=result.x,y_m=result.y)
        return result

    def calibration(self,robot):
        return [self.measurement(body) for body in self.body.collect_before_release(robot)]

    def read(self,robot):
        return self.measurement(self.body.read(robot))

    def begin_terminal(self,t):
        if self.cfg.case=='occluded':
            self.drop_at=t+.80


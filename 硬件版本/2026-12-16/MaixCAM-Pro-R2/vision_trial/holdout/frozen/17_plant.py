"""Offline simulations. The quick plant is a task simulator, not a gait model."""
from math import cos, sin, atan2
from functools import lru_cache
from senses import limit
import arena

DT = .02


class FastPlant:
    def __init__(self, form):
        if form not in ("walk", "roll"):
            raise ValueError("unknown form")
        self.form = form
        self.reset()

    def reset(self):
        self.x = self.y = self.yaw = self.vx = self.turn = 0.
        self.t = self.pan = self.tilt = 0.
        self.contact = False
        return self.state()

    def step(self, vx, vy, wz, pan=0., tilt=0.):
        if abs(vy) > 1e-7:
            raise ValueError("no sidestep")
        skid = self.form == "roll"
        self.pan += limit(limit(pan, .42) - self.pan, .018)
        self.tilt += limit(limit(tilt, .28) - self.tilt, .014)
        # Ideal rolling mode keeps momentum longer. It still has STOP as an
        # instantaneous simulation pause at the outer controller.
        self.vx += limit(limit(vx, .25 if skid else .23) - self.vx, (.43 if skid else .85) * DT)
        self.turn += limit(limit(wz, .55) - self.turn, (1.6 if skid else 2.8) * DT)
        mid = self.yaw + .5 * self.turn * DT
        x, y = self.x + self.vx * DT * cos(mid), self.y + self.vx * DT * sin(mid)
        self.contact = arena.clearance(x, y) < (.2 if skid else .16)
        if self.contact:
            self.vx = 0.
        else:
            self.x, self.y = x, y
        self.yaw = atan2(sin(self.yaw + self.turn * DT), cos(self.yaw + self.turn * DT))
        self.t += DT
        return self.state()

    def state(self):
        return dict(t=self.t, x=self.x, y=self.y, yaw=self.yaw,
                    height=.1385 if self.form == "roll" else .12,
                    fallen=False, form=self.form, pan=self.pan, tilt=self.tilt,
                    vx=self.vx, turn=self.turn, contact=self.contact)

    def hold(self):
        self.vx = self.turn = 0.

    def close(self):
        pass


@lru_cache(maxsize=1)
def _ft_factory():
    """Verify both CAD sources once, then build private three-part A/B models."""
    from physics.ft_fit.compare import data, parse_weights, private_adapter
    try:
        report = data()
        return private_adapter(report, parse_weights(report))
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError("FT 安装数据缺失或版本不一致，请按 physics/ft_fit/说明.md 重新提取") from exc


def make_plant(engine, form):
    if engine == "quick":
        return FastPlant(form)
    if engine == "ft":
        return _ft_factory()(form)
    if engine == "physics":
        from locomotion import Locomotion
        return Locomotion(form)
    raise ValueError("unknown simulation engine")


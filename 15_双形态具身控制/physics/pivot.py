"""Yaw response, initial delay, body shift and residual motion after release."""
import csv
import sys
from pathlib import Path
import math
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from locomotion import Locomotion, _wrap, DT, _AXIS, _MIRROR, _reflect_pose


class OriginalPose:
    """Undo both reflections in this process for the historical A/B only."""
    def __init__(self, bot, net):
        self.bot, self.net = bot, net

    def get_inputs(self):
        return self.net.get_inputs()

    def run(self, outputs, feeds):
        if not self.bot.right_turn:
            return self.net.run(outputs,feeds)
        name = next(iter(feeds))
        action = self.net.run(outputs, {name:_reflect_pose(feeds[name])})[0]
        return [action[:,_MIRROR]*_AXIS]


class Baseline(Locomotion):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.form == 'walk':
            self.pose = OriginalPose(self, self.pose)

    def _intent(self, vx, wz):
        self.right_turn = wz < 0.
        return super()._intent(vx, wz)

    def _roll_pivot(self, err, wz):
        return 0., err


def response(bot, rate):
    bot.reset()
    for _ in range(20):
        start = bot.step(0,0,0)
    trace = [bot.step(0,0,rate) for _ in range(150)]
    end = trace[-1]
    drift = [bot.step(0,0,0) for _ in range(50)]
    final = drift[-1]
    def angle(s):
        return math.degrees(_wrap(s['yaw']-start['yaw']))
    def shift(s):
        return 1000*math.hypot(s['x']-start['x'],s['y']-start['y'])
    expect = math.degrees(rate*DT*len(trace))
    return dict(form=bot.form, vin=bot.vin, wz=rate, target_deg=round(expect,1),
                at_05=round(angle(trace[24]),1), at_1=round(angle(trace[49]),1),
                at_2=round(angle(trace[99]),1), at_3=round(angle(end),1),
                shift_mm=round(shift(end),1), release_deg=round(angle(final)-angle(end),1),
                peak_shift_mm=round(max(map(shift, trace+drift)),1), fallen=final['fallen'])


def sweep(bot_type):
    rows = []
    for form in ('walk','roll'):
        for vin in (6.,7.4):
            bot = bot_type(form, vin=vin)
            for rate in (.55,-.55,.3,-.3,.12,-.12):
                record = response(bot,rate)
                print(*record.values(), flush=True)
                rows.append(record)
            bot.close()
    return rows


if __name__ == '__main__':
    baseline = '--baseline' in sys.argv
    vals = sweep(Baseline if baseline else Locomotion)
    filename = 'pivot_baseline.csv' if baseline else 'pivot.csv'
    with (HERE / filename).open('w', encoding='utf-8', newline='') as f:
        sink = csv.DictWriter(f,fieldnames=list(vals[0]))
        sink.writeheader()
        sink.writerows(vals)

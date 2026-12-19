"""Stress pivots from rest or immediately after a 2 s forward command."""
from pathlib import Path
import math
import numpy as np
import csv
from pivot import Locomotion, Baseline, DT

HERE = Path(__file__).resolve().parent


def run(b, initial, rate):
    start = b.reset()
    for _ in range(initial):
        start = b.step(.16,0,0)
    states = []
    for _ in range(800):
        s = b.step(0,0,rate)
        states.append(s)
        if s['fallen']:
            break
    yaw = np.unwrap([start['yaw']] + [s['yaw'] for s in states]) - start['yaw']
    peak = max(math.hypot(s['x']-start['x'], s['y']-start['y']) for s in states)
    return dict(controller=type(b).__name__,vin=b.vin,run_in=initial*DT,wz=rate,
                t=round(len(states)*DT,2),yaw_deg=round(math.degrees(yaw[-1]),1),
                peak_mm=round(peak*1000,1),vx_min=round(min(s['vx'] for s in states),3),
                fallen=states[-1]['fallen'])


if __name__ == '__main__':
    rows = []
    for cls, voltage in ((Baseline,6.),(Locomotion,6.),(Locomotion,7.4)):
        bot = cls('walk', vin=voltage)
        for pre in (0,100):
            rates = [.55,-.55,.4,-.4,.3,-.3,.2,-.2] if voltage == 6. else [.55,-.55]
            for w in rates:
                row = run(bot,pre,w)
                print(*row.values(),flush=True)
                rows.append(row)
        bot.close()
    with (HERE/'endurance.csv').open('w',encoding='utf8',newline='') as output:
        writer = csv.DictWriter(output, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

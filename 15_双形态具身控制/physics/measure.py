"""Offline response characterization. Usage: python physics/measure.py."""
from pathlib import Path
import sys
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from locomotion import Locomotion, DT, mj, ort

CASES = {
    'zero': (0, 0, 0, 0), 'forward': (.16, 0, 0, 0), 'reverse': (-.15, 0, 0, 0),
    'left': (.15, .30, 0, 0), 'right': (.15, -.30, 0, 0), 'pivot': (0, .30, 0, 0),
    'head': (0, 0, .25, .17), 'head_down': (.15, 0, -.25, -.17), 'fast_arc': (.25, .6, 0, 0),
}


def evaluate(b, cmd):
    vx, wz, pan, tilt = cmd
    b.reset()
    rows = []
    for i in range(325):
        s = b.step(vx, 0, wz, pan, tilt) if 20 <= i < 250 else b.step(0, 0, 0)
        rows.append(s)
        if s['fallen']:
            break
    end = rows[min(249, len(rows)-1)]
    final = rows[-1]
    first = rows[min(19, len(rows)-1)]
    active = rows[200:250] or rows[-1:]
    response = next(((k + 1)*DT for k, v in enumerate(rows[20:250])
                     if (v['x'] - first['x'])*np.sign(vx) >= .03), None)
    result = dict(
        t=final['t'], request=cmd, rejected=end['rejected'], fallen=final['fallen'],
        x=end['x'], y=end['y'], yaw_deg=math.degrees(np.unwrap([r['yaw'] for r in rows[:250]])[-1]),
        head_pan=np.mean([r['pan'] for r in active]), head_tilt=np.mean([r['tilt'] for r in active]),
        response_3cm=response, coast_m=math.hypot(final['x']-end['x'], final['y']-end['y']),
        min_height=min(r['height'] for r in rows), x_end=final['x'], y_end=final['y'],
    )
    return {k: round(float(v), 5) if isinstance(v, float) else v for k, v in result.items()}


if __name__ == '__main__':
    info = dict(mujoco=mj.__version__, onnxruntime=ort.__version__, numpy=np.__version__,
                seconds=[.4,4.6,1.5], command=['vx','wz','pan','tilt'])
    for voltage in (6., 7.4):
        for form in ['walk', 'roll']:
            bot = Locomotion(form, vin=voltage)
            k = f'{form}_{voltage:g}V'
            info[k] = dict(mass_g=float(bot.m.body_mass.sum() * 1e3), joints=bot.names)
            for label, cmd in CASES.items():
                r = info[k][label] = evaluate(bot, cmd)
                print(k, label, ' '.join(str(r[f]) for f in (
                    'x','y','yaw_deg','response_3cm','coast_m','head_pan','head_tilt','fallen')),flush=True)
            bot.close()
    (HERE / 'measure.json').write_text(json.dumps(info, indent=2, allow_nan=False), encoding='utf-8')

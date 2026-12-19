"""Sensitivity to contact friction. Ground truth is used only to score a lap."""
import math
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from locomotion import Locomotion, DT
import arena
from senses import line


def run(friction, duration=55, form="walk"):
    bot = Locomotion(form)
    if friction is not None:
        for name in ('floor','left_foot_collision','right_foot_collision'):
            bot.m.geom(name).friction[0] = friction
    loss = 0
    heading = last_yaw = 0.
    log = []
    reason = 'timeout'
    for i in range(int(duration / DT)):
        if i % 5 == 0:
            s = bot.state()
            pan, tilt = s['pan'], s['tilt']
            rgb = arena.camera(s['x'],s['y'],s['yaw'],pan,tilt)
            cmd = line(rgb,pan,tilt,form)
            loss = 0 if cmd['ok'] else loss+1
            err = arena.track_error(s['x'],s['y'])
            log.append([i*DT,s['x'],s['y'],s['yaw'],pan,tilt,cmd['vx'],cmd['wz'],s['drive'],s['turn'],err])
            if abs(err) > .36 or loss > 5:
                reason = 'lost'
                break
            if heading > 5.8 and s['x'] >= 0. and s['y'] < .25:
                reason = 'lap'
                break
        s = bot.step(cmd['vx'],0,cmd['wz'],0.,-.24)
        if s['fallen']:
            reason = 'fell'
            break
        dy = s['yaw'] - last_yaw
        heading += math.atan2(math.sin(dy),math.cos(dy))
        last_yaw = s['yaw']
    bot.close()
    a = np.array(log)
    print(form, 'mu', friction, reason, round(i*DT,1), round(heading,2), 'max/rms',
          np.round([abs(a[:,-1]).max(), np.mean(a[:,-1]**2)**.5],3), flush=True)
    return a


if __name__=='__main__':
    if '--regression' in sys.argv:
        for mode in ('walk','roll'):
            result = run(None,65,mode)
            prior = np.loadtxt(HERE.parent / 'checks' / f'physics_{mode}.csv', skiprows=1, delimiter=',')
            # Compare samples at the same rate with checks/compare_line.py's 5-decimal CSV.
            np.testing.assert_allclose(result[:,[0,1,2,3,4,5,6,7,10]],
                                       prior[:,[0,1,2,3,5,6,7,8,9]], rtol=0., atol=.0000051)
            print('matches saved trace', len(prior), 'samples')
        sys.exit(0)
    for fr in [.30,.35,.4,.25,.45,1.0]:
        np.savetxt(HERE / f'sweep_{fr}.csv', run(fr), delimiter=',', fmt='%.4f',
                   header='t,x,y,yaw,pan,tilt,vx_ref,wz_ref,drive,turn,error_m', comments='')

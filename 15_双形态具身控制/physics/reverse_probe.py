"""Offline probe of raw negative policy inputs, outside the public command adapter."""
from pathlib import Path
import sys
import math

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from locomotion import Locomotion, _clip


class PolicyProbe(Locomotion):
    def _intent(self, vx, wz):
        self.gait = self.form
        drive = max(-max(0., self.d.time-.4), self.raw)
        return drive, -self._yaw() if self.form=='roll' else -_clip(2.1*self._yaw(),.6)


if __name__ == '__main__':
    print('form raw x y yaw_deg fallen min_height')
    for form in ('walk','roll'):
        b = PolicyProbe(form)
        for level in ((-.05,-.1,-.2,-.3) if form=='walk' else (-.3,-.4,-.5,-.6)):
            b.reset()
            b.raw = level
            rows = [b.step(0,0,0) for i in range(250)]
            r = rows[-1]
            print(form,level,round(r['x'],3),round(r['y'],3),round(math.degrees(r['yaw']),1),
                  r['fallen'],min(z['height'] for z in rows))
        b.close()

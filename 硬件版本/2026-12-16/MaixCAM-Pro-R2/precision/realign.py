"""Second-stage reorientation when the independent lateral challenge stalls."""
from pathlib import Path
import copy
import time
import csv
import math
import json
import precision_env  # noqa: F401
from plant import make_plant
from fine_return import FineReturn, Pulse, advance, distance, _forecast, _residual

HERE=Path(__file__).resolve().parent


def realign(bot,origin=(0.,0.)):
    model=copy.copy(bot.m)
    _,lateral=_residual(bot.state(),origin)
    best=math.inf
    choice=None
    for n in (22,42,56,74,96):
        p=Pulse(n,wz=math.copysign(.55,lateral),rest=38)
        sh=_forecast(bot,model)
        peak=0.
        for i in range(n+p.rest):
            z=advance(sh,p,i)
            peak=max(peak,distance(z,origin))
            if z['fallen'] or z['contact'] or peak>.040:break
        else:
            x,y=_residual(z,origin)
            if x<0:continue
            score=abs(y)+.2*distance(z,origin)+.1*peak
            if score<best:
                choice=p
                best=score
    return choice


def _recovery_request(snapshot,goal):
    p=realign(snapshot,goal)
    if p is None:
        return None,math.inf,5
    for i in range(p.n+p.rest):
        state=advance(snapshot,p,i)
    return p,distance(state,goal),5


class RecoveryReturn(FineReturn):
    """Try one extra in-place roll reorientation after a local search stall."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.realigned=False

    def _plan(self,s):
        if (not self.planning and not self.realigned and self.bot.form=='roll'
                and self.level>=4 and len(self.plans)<self.max_rounds):
            goal=self.estimate()
            d=distance(s,goal)
            if .0034<=d<=.025:
                self.realigned=True
                self.level=0
                self._started=time.perf_counter()
                model=self._snapshot_model if self._pool else copy.copy(self.bot.m)
                snapshot=_forecast(self.bot,model)
                if self._pool:
                    self._issued_t=s['t']
                    self._issued_d=d
                    self._job=self._pool.submit(_recovery_request,snapshot,goal)
                else:
                    self._accept(*_recovery_request(snapshot,goal),d,self._started)
                return
        super()._plan(s)


def reproduce():
    b=make_plant('ft','roll')
    for n,v,w in [(20,0,0),(100,0,.55),(31,-.1,0),(40,0,0)]:
        for _ in range(n):
            b.step(v,0,w)
    original=json.loads((HERE/'ft_roll_left.json').read_text('utf8'))
    rows=[]
    def play(p):
        for i in range(p.n+p.rest):
            s=advance(b,p,i)
            if s['fallen'] or s['contact']:
                raise RuntimeError('unstable')
            rows.append((s['t'],s['x'],s['y'],s['yaw'],s['vx'],1000*distance(s,(0,0)),'pulse'))
    for row in original['plans']:
        play(Pulse(**row['pulse']))
    if abs(rows[-1][5]-original['end_mm'])>1.e-7:
        raise ValueError('Original case not replicated')
    p=realign(b)
    if p is None:
        raise ValueError('No collision-free reorientation')
    play(p)
    print('realign',p,rows[-1],flush=True)
    dock=FineReturn(b)
    n=0
    while not dock.done:
        dock.step()
        if n!=len(dock.plans):
            n=len(dock.plans)
            print(n,dock.plans[-1]['before_mm'],dock.plans[-1]['expected_mm'],flush=True)
    rows+=dock.trace
    report=dict(pivot=p.__dict__,before_mm=original['end_mm'],success=dock.success,
                after_pivot_mm=dock.plans[0]['before_mm'],reason=dock.reason,
                stop_mm=dock.stop_mm,plus2_mm=dock.after_mm,max_mm=dock.max_mm,
                end_mm=rows[-1][5],plans=dock.plans)
    dock.close()
    b.close()
    with (HERE/'realign.csv').open('w',newline='',encoding='utf8') as f:
        sink=csv.writer(f)
        sink.writerow(['time_s','x_m','y_m','yaw_rad','vx_m_s','err_mm','phase'])
        sink.writerows(rows)
    (HERE/'realign.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report['reason'],report['max_mm'])


if __name__=='__main__':
    reproduce()

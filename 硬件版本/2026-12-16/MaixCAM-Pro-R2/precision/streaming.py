"""Experimental continuous-time planning. Run on a 50 Hz loop, never on hardware."""
import csv
import json
import math
import time
import sys
from pathlib import Path
from fine_return import FineReturn, distance

HERE=Path(__file__).resolve().parent

class RollingReturn(FineReturn):
    """Advance real simulated time under zero intent while awaiting the planner.

    Discard forecasts when their starting point is no longer close. This is a
    distinct mode; the original FineReturn enforces an exactly frozen clock.
    """
    def __init__(self, robot, origin=(0.,0.), **kwargs):
        super().__init__(robot,origin,background=True,**kwargs)
        self.discards=0
        self.wait_ticks=0
        self.forecasts=[]
        self._issue=None

    def _plan(self,s):
        if not self.planning:
            self._issue=s.copy()
            super()._plan(s)
            return
        if not self._job.done():
            return
        original=self._issue
        error=distance(s,(original['x'],original['y']))
        angle=abs(math.remainder(s['yaw']-original['yaw'],math.tau))
        ok=(error<.002 and angle<.04 and abs(s['vx'])<.01 and not s['fallen'])
        self.forecasts.append(dict(seconds=s['t']-original['t'],shift_mm=error*1000,turn_rad=angle,used=ok))
        job,self._job=self._job,None
        proposal=job.result()
        if not ok:
            self.discards+=1
            if self.discards>=6:
                self.stop('prediction_stale')
            else:
                self._issue=s.copy()
                super()._plan(s)
        else:
            self._accept(*proposal,self._issued_d,self._started)

    def step(self):
        s=super().step()
        if not self.done and self.planning:
            s=self.bot.step(0.,0.,0.)
            self.wait_ticks+=1
            if s['fallen'] or s['contact']:
                self.stop('fallen' if s['fallen'] else 'clearance')
            elif self.wait_ticks>=5000:
                self.stop('continuous_timeout')
        return s


def run(form):
    from evaluate import replay
    b,_,_=replay('ft',form)
    r=RollingReturn(b)
    s0=b.state()
    name='ft_'+form+'_stream'
    history=[]
    start=time.monotonic()
    next_tick=start
    dt_max=0.
    step_max=0.
    try:
        while not r.done:
            before=time.monotonic()
            s=r.step()
            step_max=max(step_max,time.monotonic()-before)
            history.append([s['t'],s['x'],s['y'],s['yaw'],s['vx'],1000*distance(s,r.origin),
                            'planning' if r.planning else r.phase,s['height'],s['fallen'],len(r.plans)])
            if len(history)>1:
                dt_max=max(dt_max,s['t']-history[-2][0])
            next_tick+=.02
            time.sleep(max(0.,next_tick-time.monotonic()))
            if len(history)%250==0:
                print(name,len(history),r.wait_ticks,len(r.plans),r.discards,round(history[-1][5],2),flush=True)
    finally:
        r.close()
        b.close()
    with (HERE/(name+'.csv')).open('w',encoding='utf8',newline='') as stream:
        sink=csv.writer(stream)
        sink.writerow(['time_s','x_m','y_m','yaw_rad','vx_m_s','err_mm','phase','base_height_m','fallen','round'])
        sink.writerows(history)
    stats=dict(key=name,success=r.success,reason=r.reason,ticks=len(history),wall_s=time.monotonic()-start,
               start_mm=1000*distance(s0,r.origin),stop_mm=r.stop_mm,plus2_mm=r.after_mm,
               max_before_mm=max(a[5] for a in history[-201:-100]) if r.after_mm is not None else None,
               max_after_mm=max(a[5] for a in history[-101:]) if r.after_mm is not None else None,
               end_mm=history[-1][5],fallen=any(a[8] for a in history),planning_ticks=r.wait_ticks,
               state_time_s=history[-1][0]-s0['t'],dt_max_s=dt_max,max_tick_cost_ms=step_max*1000,
               discards=r.discards,forecasts=r.forecasts,plans=r.plans)
    (HERE/(name+'.json')).write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(name,{k:v for k,v in stats.items() if k not in ('plans','forecasts')},flush=True)
    return stats


if __name__=='__main__':
    for form in sys.argv[1:] or ('walk','roll'):
        run(form)

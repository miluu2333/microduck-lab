"""Record live, local Pilot missions, keeping every motion input and no pose overrides."""
import time
import json
from pathlib import Path
import precision_env  # noqa: F401
from pilot import Pilot

HERE=Path(__file__).resolve().parent
class Recorder:
    def __init__(self,robot):
        self._plant=robot
        self.steps=[]
    def __getattr__(self,key):
        return getattr(self._plant,key)
    def step(self,*args):
        self.steps.append(list(args))
        return self._plant.step(*args)
    def hold(self):
        self.steps.append([])
        return self._plant.hold()

def tour(engine,form):
    p=Pilot(engine,form)
    p.robot=Recorder(p.robot)
    seq=0
    def send(op,**payload):
        nonlocal seq
        seq+=1
        p.command(dict(op=op,stamp=time.monotonic(),epoch=p.epoch,client='return_test',seq=seq,**payload))
    try:
        send('voice',text='执行综合任务')
        deadline=time.monotonic()+.2
        stages=[]
        for _ in range(11000):
            if p.paused:break
            if time.monotonic()>=deadline:
                send('keep')
                deadline=time.monotonic()+.2
            if p.pending:
                try:p.pending[2].result(.025)
                except TimeoutError:pass
            p.tick()
            phase=p.tour.phase if p.tour else 'idle'
            if not stages or stages[-1][0]!=phase:
                s=p.robot.state()
                stages.append((phase,s['t'],s['x'],s['y'],s['yaw']))
                print(engine,form,stages[-1],flush=True)
        assert p.laps==1 and '综合任务完成' in p.reason,p.reason
        rec=dict(engine=engine,form=form,states=stages,end=p.robot.state(),commands=p.robot.steps)
        (HERE/f'{engine}_{form}_input.json').write_text(json.dumps(rec,separators=(',',':')),encoding='utf-8')
    finally:
        p.close()
if __name__=='__main__':
    for engine in ('ft','physics'):
        for form in ('walk','roll'):
            tour(engine,form)

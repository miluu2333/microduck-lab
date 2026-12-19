"""Read-only integration with sibling 75 Hz integer command and delay models."""
from __future__ import annotations
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
from dataclasses import asdict
from common import *
from visual_run import VisionLap,simulate
ROBUST=HERE.parent/'actuation/robust'
sys.path.insert(0,str(ROBUST))
from candidates import PLANS
from control import controller
from delay import Delayed
from protocol import MODES,HELD

class QueuedVision(VisionLap):
    def __init__(self,b,*,plan,mode,seed,**kw):
        super().__init__(b,**kw)
        if int(seed) in {s[0] for s in HELD.values()}:raise ValueError('Reserved sensor seed')
        if mode not in MODES:raise ValueError('Invalid actuator transport')
        self.plan=plan
        self.control=Delayed(controller(b.form,b.zero,b.names,PLANS[plan]),mode,int(seed))

def exercise(form,plan=None,mode='mix6',seed=914,vision='raw'): 
    seed=int(seed)
    plan=plan or ('walkhip2' if form=='walk' else 'mean')
    tag=f'queue_{plan}_{mode}_{seed}'
    if vision!='raw':tag+='_'+vision
    key=tag+'_'+form
    obj=[]
    def build(b,**kw):
        c=QueuedVision(b,plan=plan,mode=mode,seed=seed,**kw)
        obj.append(c)
        return c
    if vision=='raw':
        m=simulate(form,tag,vision_options=dict(alpha=.24,beta=.018),factory=build)
    else:
        from ablation import trial
        m=trial(form,vision,'standard',seed,factory=build,tag_override=tag)
    c=obj.pop()
    tr=np.array(c.trace)
    tx=np.array(c.control.arrivals,dtype=int)
    cmd=c.control.command
    assert len(tx)==cmd.packets and len(tr)==1+cmd.tick
    assert np.array_equal(tx[:,0],(np.arange(len(tx))*200+74)//75)
    lag=tx[:,1]-tx[:,0]
    assert 1<=min(lag)<=max(lag)<=2 and cmd.max_tick_error<=.5
    stats=dict(plan=plan,settings=asdict(PLANS[plan]),mode=mode,seed=seed,packets=len(tx),
               ids=cmd.ids,mean_packet_delay_ms=float(lag.mean()*5),max_quant_ticks=cmd.max_tick_error,
               counts=[cmd.low,cmd.high],slow_packets=int(sum(lag==2)),passed=False)
    if c.complete:
        first=c.lap_samples-4
        while tr[first,1]<0:first+=1
        assert tr[first-1,1]<0<=tr[first,1]
        peak5=float(max(tr[first:,-1]))
        stats.update(peak_radius_5ms_mm=peak5,passed=bool(m['success'] and peak5<=5.))
    np.savetxt(HERE/(key+'.queue.csv'),tx,delimiter=',',header='sent_step,applied_step',comments='',fmt='%d')
    m.update(transport=stats)
    (HERE/(key+'.json')).write_text(json.dumps(m,indent=2),encoding='utf8')
    print('TRANSPORT',key,stats,flush=True)
    return m

if __name__=='__main__':exercise(*sys.argv[1:])

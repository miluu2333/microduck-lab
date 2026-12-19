"""Fresh unmodified FT plant, exact original scoring, distinct local archive."""
from pathlib import Path
from dataclasses import asdict
import time,json,argparse,hashlib
from control import controller,np
from delay import Delayed
from protocol import HELD
from bench_act import plant,PrecisionStop,config,report
HERE=Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(form,case,mode,label,plan,cfg,group='tune',archive=False):
    target=HERE/group
    target.mkdir(exist_ok=True)
    key=f'{form}_{label}_{case}_{mode}'
    assert Path(key).name==key
    out=target/(key+'.json')
    if out.exists():
        prev=json.loads(out.read_text(encoding='utf8'))
        assert type(plan)(**prev['plan'])==plan
        print(key,'cached',prev['reason'],round(prev['max_mm'],4),flush=True)
        return prev
    print('start',key,flush=True)
    t0=time.monotonic()
    b=plant.make_plant('ft',form)
    try:
        c=PrecisionStop(b,profile='standard',**cfg)
        command=controller(form,b.zero,b.names,plan)
        c.control=Delayed(command,mode,cfg['seed'])
        while not c.done:
            c.step()
        stats=report(c)
        t=np.asarray(c.trace)
        a=np.asarray(c.control.arrivals,dtype=np.int32)
        assert np.array_equal(a[:,0],(np.arange(len(a))*200+74)//75)
        delay=a[:,1]-a[:,0]
        assert 1<=delay.min()<=delay.max()<=2
        assert command.max_tick_error<=.5
        assert len(t)==1+command.tick
        is_ok=False
        if c.complete and c.reason in ('verified','parking_limit','tracking_limit'):
            i=c.lap_samples-4
            while t[i,1]<0:i+=1
            assert t[i-1,1]<0<=t[i,1]
            stop5=t[i:,-1].max()
            is_ok=bool(c.success and stop5<=5.)
            stats.update(post5_mm=stop5,first5_s=t[i,0],brake_rel_cross_ms=1000*(command.brake_time-t[i,0]),
                last4_mm=t[-801:,-1].max(),last2_mm=t[-401:,-1].max())
        # Retain unrounded traces for every complete evaluation, including failures.
        key_data=dict(trace=t,columns=c.columns,send_apply_tick=a)
        if archive:key_data['joint_id']=command.ids
        tr=target/(key+'.npz')
        np.savez_compressed(tr,**key_data)
        result=dict(key=key,form=form,scenario=case,latency=mode,plan_id=label,plan=asdict(plan),
                    conditions=cfg,ids=command.ids,packets=command.packets,max_quant_error_tick=command.max_tick_error,
                    peak_target_rad_s=command.peak_target_rate,raw_range=[command.low,command.high],
                    mean_lag_ms=float(5*delay.mean()),slow_packets=int((delay==2).sum()),
                    max_interarrival_ms=int(5*np.diff(a[:,1]).max()),
                    elapsed_wall_s=time.monotonic()-t0,trajectory_sha256=digest(tr),
                    passes_5ms=is_ok,**stats)
        out.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
        print(key,c.reason,*['-' if v is None else round(v,4) for v in
              (c.max_mm,stats.get('post5_mm'),c.last4_speed_mm_s,c.lap_seconds,result['elapsed_wall_s'])],
              flush=True)
        return result
    finally:
        b.close()


if __name__=='__main__':
    from candidates import PLANS
    parser=argparse.ArgumentParser()
    parser.add_argument('plans',nargs='+',choices=PLANS)
    parser.add_argument('--cases',nargs='+',default=['biasB','biasD'])
    parser.add_argument('--lags',nargs='+',default=['d10'])
    parser.add_argument('--form',default='roll',choices=('roll','walk'))
    args=parser.parse_args()
    for label in args.plans:
        for mode in args.lags:
            for case in args.cases:
                assert case not in HELD
                run(args.form,case,mode,label,PLANS[label],config(case))


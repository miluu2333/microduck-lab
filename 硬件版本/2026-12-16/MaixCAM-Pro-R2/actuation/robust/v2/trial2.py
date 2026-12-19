"""Isolated v2 rollouts. Truncated screens are strictly separate from complete laps."""
from holdout2 import HERE,V2
from feedback import host,Option,np
from bench_act import plant,PrecisionStop,report
from protocol import HELD,held_config,MODES
from delay import Delayed
from rollout import digest
from dataclasses import asdict
import argparse,time,json


def session(form,label,option,case,cfg,mode,stage='development',horizon=0,encoding='round',expected=None):
    if stage=='validation':
        assert case in V2 and horizon==0 and encoding=='round'
    else:assert case not in V2 and cfg['seed'] not in {row[0] for row in V2.values()}
    if horizon:assert stage=='screen'
    folder=HERE/stage
    folder.mkdir(exist_ok=True)
    key=f'{form}_{label}_{case}_{mode}'
    if horizon:key+=f'_t{horizon}'
    if encoding!='round':key+='_'+encoding
    out=folder/(key+'.json')
    if out.exists():
        prev=json.loads(out.read_text(encoding='utf8'))
        assert prev['plan']==asdict(option) and prev['conditions']==json.loads(json.dumps(cfg))
        print(key,'cached',prev['reason'],round(prev['max_mm'],5),flush=True)
        return prev
    began=time.monotonic()
    b=plant.make_plant('ft',form)
    try:
        print('start',key,flush=True)
        c=PrecisionStop(b,profile='standard',**cfg)
        cmd=host(form,b.zero,b.names,option,encoding)
        c.control=Delayed(cmd,mode,cfg['seed'])
        # A screen always has a fixed wall of simulated time, independent of error.
        target=round(horizon/.02)
        for _ in range(target if horizon else 30002):
            if c.done:break
            c.step()
        t=np.array(c.trace)
        a=np.array(c.control.arrivals,dtype=np.int32)
        assert np.array_equal(a[:,0],(np.arange(len(a))*200+74)//75)
        delay=a[:,1]-a[:,0]
        assert delay.min()>=1 and delay.max()<=2 and cmd.max_tick_error<=.5
        if expected:
            with np.load(expected) as ref:
                assert np.array_equal(ref['trace'][:len(t)],t)
                assert np.array_equal(ref['send_apply_tick'][:len(a)],a)
        if horizon:
            stats=dict(reason='fixed_screen' if not c.done else c.reason,seconds=c.seconds,
                       max_mm=c.max_mm,peak_time_s=float(t[abs(t[:,4]).argmax(),0]),
                       rms_mm=c.rms_mm,exceed_samples=c.exceed_samples,
                       samples=len(t),success=False)
        else:
            assert c.done
            stats=report(c)
        passed=False
        if not horizon and c.complete and c.reason in ('verified','parking_limit','tracking_limit'):
            i=c.lap_samples-4
            while t[i,1]<0:i+=1
            assert t[i-1,1]<0<=t[i,1]
            stop=t[i:,-1].max()
            passed=bool(c.success and stop<=5)
            stats.update(post5_mm=stop,first5_s=t[i,0],brake_rel_cross_ms=1000*(cmd.brake_time-t[i,0]),
                         last4_mm=t[-801:,-1].max(),last2_mm=t[-401:,-1].max())
        tr=folder/(key+'.npz')
        np.savez_compressed(tr,trace=t,columns=c.columns,send_apply_tick=a)
        result=dict(key=key,form=form,scenario=case,latency=mode,plan_id=label,plan=asdict(option),
                conditions=cfg,ids=cmd.ids,packets=cmd.packets,max_quant_error_tick=cmd.max_tick_error,
                encoder=encoding,peak_target_rad_s=cmd.peak_target_rate,stage=stage,horizon=horizon,
                raw_range=[cmd.low,cmd.high] if encoding=='round' else None,
                mean_lag_ms=float(5*delay.mean()),slow_packets=int((delay==2).sum()),
                max_interarrival_ms=int(5*np.diff(a[:,1]).max()),
                elapsed_wall_s=time.monotonic()-began,trajectory_sha256=digest(tr),passes_5ms=passed,**stats)
        out.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
        print(key,stats['reason'],*[round(v,4) if v is not None else '-' for v in
              (c.max_mm,stats.get('post5_mm'),stats.get('peak_time_s'),c.seconds,result['elapsed_wall_s'])],
              flush=True)
        return result
    finally:b.close()


if __name__=='__main__':
    from options import OPTIONS
    p=argparse.ArgumentParser()
    p.add_argument('labels',nargs='+',choices=OPTIONS)
    p.add_argument('--cases',nargs='+',choices=HELD)
    p.add_argument('--lags',nargs='+',choices=MODES)
    p.add_argument('--horizon',type=int,default=0)
    p.add_argument('--float',action='store_true')
    p.add_argument('--match',action='store_true')
    args=p.parse_args()
    for label in args.labels:
        walk=label.startswith('w')
        form='walk' if walk else 'roll'
        for case in args.cases or (['nw'] if walk else ['se']):
            for mode in args.lags or (['d10'] if walk else ['mix75']):
                expected=None
                if args.match:
                    assert label in ('r0','w0') and not args.float
                    base='walkhip2' if walk else 'mean'
                    expected=HERE.parent/'validation'/f'{form}_{base}_{case}_{mode}.npz'
                session(form,label,OPTIONS[label],case,held_config(case),mode,
                        'screen' if args.horizon else 'development',args.horizon,'float' if args.float else 'round',expected)

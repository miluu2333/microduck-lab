"""Score read-only trajectory archives. Never feeds results to a controller."""
from collections import defaultdict
import csv,json,math,argparse
from control import np
from validate_robust import HERE,verify,digest
from protocol import HELD,MODES,VALIDATION,held_config
import arena
from precision_lap import L,R,H


def arc_xy(x,y):
    return np.where(x>H,H+R*np.arctan2(x-H,R-y),
           np.where(x< -H,3*H+R*(np.arctan2(x+H,R-y)+math.tau),
           np.where(y>R,2*H+math.pi*R-x,x)))


def audit(path,frozen=None):
    d=json.loads(path.read_text(encoding='utf8'))
    form,case,mode=d['form'],d['scenario'],d['latency']
    if frozen:
        assert case in HELD and d['plan']==frozen['plan'][form]
        assert d['conditions']==json.loads(json.dumps(held_config(case)))
    else:assert case not in HELD
    archive=path.with_suffix('.npz')
    assert digest(archive)==d['trajectory_sha256']
    with np.load(archive) as z:
        t=z['trace']
        a=z['send_apply_tick']
    assert t.shape==(d['samples'],11) and a.shape==(d['packets'],2)
    assert np.all(np.isfinite(t)) and np.max(abs(t[0,:3]))==0
    assert np.max(abs(np.diff(t[:,0])-.005))<1e-10
    assert np.array_equal(a[:,0],(np.arange(len(a))*200+74)//75)
    assert a[-1,0]<len(t)-1<=(len(a)*200+74)//75
    lag=a[:,1]-a[:,0]
    assert 1<=lag.min()<=lag.max()<=2 and np.diff(a[:,1]).min()>0
    if mode in ('mix6','mix75'):
        u=np.random.default_rng(d['conditions']['seed']+982021).random(len(a))
        slow=u<(.2 if mode=='mix6' else .5)
    elif mode=='pulse':
        slow=(np.arange(len(a))%10>=8)
    else:
        slow=np.full(len(a),mode=='d10')
    assert np.array_equal(slow,lag==2)
    assert 0<=d['raw_range'][0]<=d['raw_range'][1]<=4095 and d['max_quant_error_tick']<=.5
    assert d['ids']==[20,21,22,23,24,30,31,32,33,10,11,12,13,14]
    err=1000*np.abs(arena.track_error(t[:,1],t[:,2]))
    home=1000*np.hypot(t[:,1],t[:,2])
    assert np.max(abs(home-t[:,-1]))<1e-8 and np.array_equal(err,abs(t[:,4]))
    assert np.max(err)==d['max_mm'] and int(np.sum(err>5))==d['exceed_samples']
    i=d['lap_samples']-1
    passed=False
    if d['complete'] and d['reason'] in ('verified','tracking_limit','parking_limit'):
        assert t[i-4,1]<0<=t[i,1] and abs(t[i,2])<.25
        arc=np.unwrap(arc_xy(*t[:i+1,1:3].T),period=L)
        assert arc[-1]-arc[0]>=L-1e-10 and np.unwrap(t[:i+1,7])[-1]>math.tau-.48
        j=i-3
        while t[j,1]<0:j+=1
        assert t[j-1,1]<0<=t[j,1]
        speed=1000*np.hypot(t[-801:,8],t[-801:,9])
        assert t[-1,0]-d['events'][-1][1]>=4.5-1e-8
        assert abs(speed.max()-d['last4_speed_mm_s'])<1e-8
        assert abs(home[i:].max()-d['stop_peak_mm'])<1e-8
        assert abs(home[j:].max()-d['post5_mm'])<1e-8
        assert abs(home[-401:].max()-d['last2_mm'])<1e-8
        assert abs(home[-801:].max()-d['last4_mm'])<1e-8
        assert bool(err.max()<=5 and home[i:].max()<=5 and speed.max()<5)==d['success']
        passed=bool(d['success'] and home[j:].max()<=5)
    assert passed==d['passes_5ms']
    keys=('key','form','plan_id','scenario','latency','packets','mean_lag_ms','max_interarrival_ms',
          'max_mm','rms_mm','exceed_samples','post5_mm','last4_mm','last2_mm','stop_mm',
          'last4_speed_mm_s','brake_rel_cross_ms','lap_seconds','reason','passes_5ms','peak_target_rad_s',
          'peak_roll_deg','peak_pitch_deg','max_quant_error_tick','trajectory_sha256')
    return {k:d.get(k) for k in keys}


def main(which):
    frozen=verify() if which=='validation' else None
    rows=[audit(p,frozen) for p in sorted((HERE/which).glob('*.json'))]
    if frozen:
        assert len(rows)==len(VALIDATION)
        assert set((r['form'],r['scenario'],r['latency']) for r in rows)==set(VALIDATION)
    output=HERE/(which+'.csv')
    with output.open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print('Verified',len(rows),which,'traces;',sum(r['passes_5ms'] for r in rows),'passed')
    if frozen:
        results=[]
        groups=defaultdict(list)
        for r in rows:groups[r['form'],r['latency']].append(r)
        for form in ('roll','walk'):
            for mode in MODES:
                part=groups[form,mode]
                assert len(part)==len(HELD)
                result={'form':form,'lag':mode,'passed':sum(r['passes_5ms'] for r in part),
                        'total':len(part)}
                for k in ('max_mm','post5_mm','last4_mm','last2_mm','stop_mm','last4_speed_mm_s','max_interarrival_ms'):
                    vals=[r[k] for r in part if r[k] is not None]
                    result[k]=round(max(vals),5) if len(vals)==len(part) else None
                result['mean_lag_ms']=round(sum(r['mean_lag_ms'] for r in part)/len(part),5)
                results.append(result)
                print(form,mode,result['passed'],result['max_mm'],result['post5_mm'])
        (HERE/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('which',choices=('tune','validation'))
    main(p.parse_args().which)


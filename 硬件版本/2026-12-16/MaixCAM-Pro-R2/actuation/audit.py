"""Offline independent scoring of saved 5 ms trajectories. No rollout needed."""
from bench_act import CAL,HERE,ROOT,LINE,hashlib,json,math,np
import arena
import csv


def verify(f,baseline=False):
    r=json.loads(f.read_text(encoding='utf8'))
    with np.load(f.with_suffix('.npz')) as z:
        t=z['trace']
    assert t.shape==(r['samples'],11) and np.all(np.isfinite(t))
    assert abs(t[0,0])<1e-12 and np.allclose(np.diff(t[:,0]),.005,rtol=0,atol=1e-10)
    line=1000*np.abs(arena.track_error(t[:,1],t[:,2]))
    home=1000*np.hypot(t[:,1],t[:,2])
    assert np.allclose(home,t[:,-1],atol=1e-10,rtol=0)
    assert line.max()==r['max_mm']
    assert int(np.sum(line>5))==r['exceed_samples']
    brakes=[e for e in r['events'] if e[0]=='brake']
    if not baseline:
        assert ((len(t)-2)*r['hz']//200)+1==r['packets']
        if r['encoding']=='round':assert r['max_quant_error_tick']<=.5
    row=dict(key=f.stem,origin='line_precision/tests' if baseline else 'results',form=r['form'],
             hz=r.get('hz',200),encoding=r.get('encoding','float'),case=r.get('scenario',r.get('case')),
             command_lag_ms=5*r.get('delay',0),peak_mm=float(line.max()),over_5mm=int((line>5).sum()),
             lap_s=r['lap_seconds'],reason=r['reason'],passed=r['success'])
    if r['complete']:
        i=r['lap_samples']-1
        assert t[i-4,1]<0<=t[i,1] and abs(t[i,2])<.25
        assert r['progress_m']>=r['lap_length_m']-1e-8 and r['winding']>math.tau-.48
        # Find the first 5-ms directional crossing near the 20-ms criterion.
        j=i-3
        while t[j,1]<0:j+=1
        assert j<=i and t[j-1,1]<0
        assert len(brakes)==1 and t[-1,0]-brakes[0][1]>=4.5-1e-8
        assert abs(max(home[i:])-r['stop_peak_mm'])<1e-8
        speed=1000*np.hypot(t[-801:,8],t[-801:,9])
        assert abs(speed.max()-r['last4_speed_mm_s'])<1e-8
        assert bool(line.max()<=5 and home[i:].max()<=5 and speed.max()<5)==r['success']
        row.update(brake_rel_cross_ms=1000*(brakes[0][1]-t[j,0]),post_cross_mm=home[j:].max(),
                   last4_mm=home[-801:].max(),last2_mm=home[-401:].max(),end_mm=home[-1],
                   speed4_mm_s=speed.max(),passed_5ms=bool(r['success'] and home[j:].max()<=5))
    else:assert not r['success']
    row.update(peak_target_rad_s=r.get('peak_target_rad_s'),min_raw=(r.get('raw_range')or[None,None])[0],
               max_raw=(r.get('raw_range')or[None,None])[1],trace_sha256=digest(f.with_suffix('.npz')))
    return row


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def main():
    rows=[verify(LINE/'tests'/f'standard_{form}_{case}.json',True)
          for form in ('roll','walk') for case in ('exact','biasB')]
    rows.extend(verify(f) for f in sorted((HERE/'results').glob('*.json')))
    with (HERE/'summary.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    base=ROOT/'12_复刻参考/microduck-replica'
    ctl=ROOT/'15_双形态具身控制'
    bench=ROOT/'06_MaixCAM/device/bench'
    files=[LINE/s for s in ['precision_stop.py','precision_lap.py','stop_test.py']]
    files+=[ctl/s for s in ['arena.py','plant.py','locomotion.py','physics/ft_fit/geometry.json']]
    files+=[CAL,base/'tools/servo-web/server.py',base/'tools/FeeTech_HD1910M_Servo/HD-1910-C001串型规格书20260907.pdf',
            base/'software/training/src/mjlab_microduck/robot/hd1910/1910_m6.json',
            bench/'maixcam_control_loopback.py',bench/'maixcam_hd1910_loopback_2026-12-05.log',
            bench/'velstand_native.cpp',HERE/'bench_act.py',HERE/'test_act.py',HERE/'audit.py']
    (HERE/'inputs.sha256').write_text(''.join(f'{digest(f)}  {f.relative_to(ROOT.parent).as_posix()}\n'
                                      for f in files),encoding='utf-8')
    print(len(rows),'traces verified,',sum(r['passed'] for r in rows),'passed,',
          sum(r['passed']!=r.get('passed_5ms',False) for r in rows),'changed at 5 ms crossing')


if __name__=='__main__':main()

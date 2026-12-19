"""Offline audit of roller 7.40 V development trials and frozen paired validation."""
import run as f
from run import HOME,SEEDS,q,read,v
from common import np,arena,L
from dataclasses import asdict
import csv,math,json,sys
FORMS={'roll':'mean'}
RESULTS=HOME/'holdout'/'740'
REFERENCE=HOME.parent/'supply_trial'/'matched'/'740'
pr=read(v.VISION/'holdout/protocol.json')['protocol']
pr['options']['codec']=True
def audit(form,seed,where=RESULTS):
    key=f'queue_{FORMS[form]}_mix6_{seed}_fusion_jpeg_{form}'
    row=dict(key=key,form=form,seed=seed,complete=False,approved=False,reason='未完成')
    def p(suffix):return where/(key+'.'+suffix)
    if p('error').exists():
        row['reason']='执行异常，见 .error'
        return row
    if not all(p(ext).exists() for ext in ('json','npz','queue.csv')):return row
    m=json.loads(p('json').read_text())
    tx=m['transport']
    assert m['form']==form and tx['plan']==FORMS[form] and seed==tx['seed']
    assert m['period']==20 and m['profile']=='standard' and m['options']==pr['options']
    assert tx['mode']=='mix6'
    info=read(p('plant.json'))
    hd=read(f.locomotion.HD)
    assert info['vin']==7.40 and info['step']==.005 and info['seed']==seed
    assert abs(info['torque_bound_nm']-7.4*hd['kt']/hd['R'])<1e-10
    assert info['source']==v.sha(f.locomotion.HD)
    assert v.sha(p('npz'))==read(p('done.json'))['trace_sha256']
    if where==REFERENCE:
        assert tx['settings']==asdict(f.INITIAL)
        row['group']='original'
    else:
        started=read(p('started.json'))
        assert started['files']==f.files() and started['plan']==tx['settings']
        assert info['protocol']==v.sha(HOME/'protocol.json')
        row['group']=started['series']
        if where==RESULTS:
            lock=read(f.LOCK)
            assert lock['files']==f.files() and lock['settings']==tx['settings'] and lock['seeds']==list(SEEDS)
            assert seed in SEEDS and started['locked']==v.sha(f.LOCK) and lock['at']<started['at']
        else:assert seed not in SEEDS
    row.update(tx['settings'])
    sent,received=np.loadtxt(p('queue.csv'),dtype=int,skiprows=1,delimiter=',',ndmin=2).T
    assert len(sent)==tx['packets'] and tx['max_quant_ticks']<=.5 and len(tx['ids'])==14
    np.testing.assert_array_equal(sent,(np.arange(len(sent))*200+74)//75)
    delay=1+(np.random.default_rng(seed+982021).random(len(sent))<.2).astype(int)
    np.testing.assert_array_equal(received-sent,delay)
    with np.load(p('npz')) as d:
        tr=d['trace']
        target=d['target_rad']
        assert target.shape==(len(tr)-1,14) and np.isfinite(target).all()
        applied=received[received<len(target)]
        # Before the first arrival the original neutral stance is held. Thereafter
        # every actual actuator setpoint must equal the last accepted packet.
        changed=np.flatnonzero(np.any(np.diff(target,axis=0)!=0,axis=1))+1
        assert np.isin(changed,applied).all()
        calibration=f.bench_act.tomllib.loads(f.bench_act.CAL.read_text(encoding='utf8'))['joints']
        motors=[j for j in calibration if (j['name'],j['id'])!=('mouth',34)]
        assert list(d['joint_names'])==[j['name'] for j in motors]
        assert tx['ids']==[j['id'] for j in motors]
        nominal=np.array([j['zero_raw'] for j in motors])
        sign=np.array([j['direction'] for j in motors])
        raw=nominal+target[applied]*sign*(4096/math.tau)
        np.testing.assert_allclose(raw,np.rint(raw),rtol=0,atol=1e-9)
        assert np.min(raw)>=0 and np.max(raw)<=4095
        row.update(accepted_packets=len(applied),changes=len(changed),
            neutral_steps=int(applied[0]),min_count=int(np.rint(raw.min())),max_count=int(np.rint(raw.max())))
        assert len(d['input_frame'])==len(tr)-1
        assert len(d['vision'])==m['located'] and len(d['vision'])+m['dropped']==m['processed']
        assert len(d['rgb'])==len(d['frame_step'])
    t,x,y,z,e,roll,pitch,yaw,vx,vy,r=tr.T
    assert t[0]==x[0]==y[0]==yaw[0]==0 and np.isfinite(tr).all()
    assert len(t)==m['samples']
    np.testing.assert_allclose(np.diff(t),.005,rtol=0,atol=1e-10)
    # Derive error and radius from coordinates, without recorded scorer fields.
    H,R=arena.HALF,arena.RADIUS
    lateral=1000*(np.hypot(np.maximum(abs(x)-H,0),y-R)-R)
    rad=np.hypot(x,y)*1000
    np.testing.assert_allclose(lateral,e,rtol=0,atol=1e-9)
    np.testing.assert_allclose(rad,r,rtol=0,atol=1e-9)
    # Search the ENTIRE trace at native 5 ms resolution, independent of 20 ms gate.
    arc=np.where(x>H,H+R*np.arctan2(x-H,R-y),
            np.where(x< -H,3*H+R*(np.arctan2(x+H,R-y)+math.tau),
            np.where(y>R,2*H+math.pi*R-x,x)))
    distance=np.unwrap(arc,period=L)
    winding=np.unwrap(yaw)
    candidates=np.flatnonzero((x[:-1]<0)&(x[1:]>=0)&(abs(y[1:])<.25)&
                 (winding[1:]>math.tau-.48)&(distance[1:]>=L-1e-10))+1
    peak=float(np.max(abs(lateral)))
    speed=1000*np.hypot(vx,vy)
    worst=float(speed[-801:].max()) if len(speed)>=801 else None
    excess=np.flatnonzero(np.abs(lateral)>5.)
    assert abs(peak-m['max_mm'])<1e-9 and len(excess)==m['exceed_samples']
    row.update(reason=m['reason'],complete=m['complete'],samples=len(t),elapsed_s=round(float(t[-1]),3),
            frames=m['processed'],missed=m['dropped'],packets=len(sent),delay_ms=float(np.mean(delay)*5),
            peak_mm=peak,peak_s=round(float(t[np.argmax(abs(lateral))]),3),
            rms_mm=float(np.sqrt(np.mean(lateral**2))),excess_count=len(excess),
            first_excess_s=round(float(t[excess[0]]),3) if len(excess) else None,
            original_lap_s=round(m['lap_seconds'],3) if m['complete'] else None,
            crossings=len(candidates),last4_mm_s=worst,final_mm=float(rad[-1]))
    if m['complete']:
        assert len(candidates)>0 and m['lap_samples']<=len(t)
        n=m['lap_samples']
        assert x[n-5]<0<=x[n-1] and distance[n-1]>=L-1e-10 and winding[n-1]>math.tau-.48
        assert abs(t[n-1]-m['lap_seconds'])<1e-9
    if len(candidates):
        i=int(candidates[0])
        bound=float(rad[i:].max())
        row.update(crossing_index=i,crossing5_s=round(float(t[i]),3),
              crossing_radius_mm=float(rad[i]),arc5_m=float(distance[i]),winding5_rad=float(winding[i]),
              lap5_rms_mm=float(np.sqrt(np.mean(lateral[:i+1]**2))),postpeak_mm=bound,
              postpeak_s=round(float(t[i+np.argmax(rad[i:])]),3),
              postexcess_count=int(np.sum(rad[i:]>5.)))
        row['approved']=bool(m['success'] and m['complete'] and peak<=5. and bound<=5.
                           and worst is not None and worst<5.)
        if not row['approved'] and m['success']:row['reason']='early_crossing_limit'
    assert not row['approved'] or tx['passed']
    row['side_peak_deg']=float(max(abs(roll))*180/math.pi)
    row['pitch_peak_deg']=float(max(abs(pitch))*180/math.pi)
    row['peak_in_bend']=bool(abs(x[np.argmax(abs(lateral))])>H)
    row['est_max_mm']=m['track_est_error_mm'][-1]
    row['lap_avg_mm_s']=1000*L/m['lap_seconds'] if m['complete'] else None
    if not row['complete'] and row['reason']=='no_crossing':row['reason']='未完成正向越线'
    return row

def show(x,nd=3):
    if x is None:return '—'
    if isinstance(x,float):return f'{x:.{nd}f}'
    return str(x)

def collect():
    rows=[audit('roll',914,REFERENCE)]
    for p in sorted((HOME/'dev').glob('*/740/*_roll.done.json'),key=lambda p:p.stat().st_mtime):
        rows.append(audit('roll',int(p.name.split('_')[3]),p.parent))
    if f.LOCK.exists():
        rows.extend(audit('roll',s) for s in SEEDS)
    return rows
def summary():
    rows=collect()
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (HOME/'audit.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (HOME/'audit.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    for r in rows:
        print(r.get('group'),r['seed'],*[show(r.get(k)) for k in
          ('peak_mm','postpeak_mm','last4_mm_s','lap_avg_mm_s','rms_mm','est_max_mm','excess_count','side_peak_deg','pitch_peak_deg','reason')])
if __name__=='__main__':summary()

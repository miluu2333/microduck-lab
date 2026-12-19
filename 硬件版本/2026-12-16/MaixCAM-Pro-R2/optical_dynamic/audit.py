"""Independent optical and trajectory audit. No simulation."""
import dynamic as f
from dynamic import HOME,TRIALS,q,read,v
from common import np,arena,L
import csv,math,json
FORMS=v.plan
RESULTS=HOME/'calibrated'/'740'
pr=read(v.VISION/'holdout/protocol.json')['protocol']
pr['options']['codec']=True
def audit(form,seed,where=RESULTS):
    key=f'queue_{FORMS[form]}_mix6_{seed}_fusion_jpeg_{form}'
    row=dict(key=key,form=form,seed=seed,complete=False,approved=False,reason='未完成')
    def p(suffix):return where/(key+'.'+suffix)
    code=int(where.name)
    row.update(voltage=code/100)
    case=where.parent.name
    row['case']=case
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
    assert info['vin']==code/100 and info['step']==.005 and info['seed']==seed
    assert abs(info['torque_bound_nm']-code/100*hd['kt']/hd['R'])<1e-10
    assert info['source']==v.sha(f.locomotion.HD)
    assert v.sha(p('npz'))==read(p('done.json'))['trace_sha256']
    assert info['protocol']==v.sha(HOME/'protocol.json')
    assert tx['settings']==f.settings(form)
    assert where==f.prefix(case,form).parent
    cal=read(HOME/'estimated.json')
    start=read(p('start.json'))
    assert start['timestamp']>cal['timestamp'] and start['calibration_sha256']==v.sha(HOME/'estimated.json')
    assert start['protocol']==info['protocol'] and start['settings']==tx['settings']
    corrected=case=='calibrated'
    conf=(cal['cx'],cal['tilt'],cal['height']) if corrected else f.GUESS
    exposure=cal['meter'] if corrected else 1.
    assert (start['cx'],start['add_tilt'],start['h'])==conf and start['divisor']==exposure
    row.update(torque_bound_nm=info['torque_bound_nm'])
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
        archived=d['rgb']
        est=d['input_frame']
        observed=d['vision']
        with np.load(p('camera.npz')) as replay:
            angles=replay['angles']
            assert len(angles)==m['processed']
            np.testing.assert_allclose(angles[:,2]-angles[:,1],conf[1],rtol=0,atol=1e-12)
            np.testing.assert_array_equal(replay['after_gain'],np.array([f.f.radiometry(img,f.GAIN) for img in archived]))
            frames=replay['used']
            np.testing.assert_array_equal(frames,np.array([f.f.radiometry(img,1/exposure) for img in replay['after_gain']]))
            n_ok=0
            orig=f.pixels.CX,f.pixels.HEIGHT
            f.pixels.CX,f.pixels.HEIGHT=conf[0],conf[2]
            try:
                for frame,step in zip(frames,d['frame_step']):
                    pan,tilt,corrected_angle,*prior=angles[step//20]
                    seen=observed[abs(observed[:,0]-.005*step)<1.e-7]
                    if len(seen)==0:continue
                    assert len(seen)==1
                    pose,details=f.pixels.locate(frame,pan,corrected_angle,tuple(prior),codec=True,tilt_prior=.0018)
                    np.testing.assert_allclose(seen[0,1:],[*pose,*details,*prior,pan,tilt],rtol=0,atol=1.e-10)
                    n_ok+=1
            finally:
                f.pixels.CX,f.pixels.HEIGHT=orig
            row.update(archived_frames=len(frames),replayed_matches=n_ok)
        if len(observed):
            idx=np.rint(observed[:,0]*200).astype(int)
            raw_mm=1000*np.linalg.norm(observed[:,1:3]-tr[idx,1:3],axis=1)
            row.update(raw_xy_max=float(np.max(raw_mm)),raw_xy_bad=int(np.sum(raw_mm>5.)))
        fused=1000*np.linalg.norm(est[:,1:3]-tr[:-1,1:3],axis=1)
        row.update(fused_xy_max=float(np.max(fused)),fused_xy_bad=int(np.sum(fused>5.)))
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
    row['travel_m']=float(distance[-1])
    row['last_pose_radius_mm']=row['final_mm']
    row['last4_recorded_peak_mm_s']=row['last4_mm_s']
    if not row['complete']:row['final_mm']=row['last4_mm_s']=None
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


def report():
    current=f.condition()
    assert json.loads(json.dumps(current))=={k:val for k,val in read(HOME/'protocol.json').items() if k!='frozen'}
    cal=read(HOME/'estimated.json')
    assert v.sha(HOME/'fixture_only.npz')==cal['source']
    with np.load(HOME/'fixture_only.npz') as r:
        est,gain,rms,hold=f.f.calibrate(f.GUESS,r['card'],r['boards'])
    np.testing.assert_allclose([*est,gain,rms,hold],[cal['cx'],cal['tilt'],cal['height'],cal['meter'],cal['fit_rms_px'],cal['hold_rms_px']],rtol=0.,atol=1.e-12)
    rows=[audit(form,914,HOME/case/'740') for case in TRIALS for form in FORMS]
    with (HOME/'summary.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    (HOME/'summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    for r in rows:
        print(r['case'],r['form'],r['approved'],*[show(r.get(k),6) for k in [
            'peak_mm','postpeak_mm','final_mm','last4_mm_s','rms_mm','excess_count','crossing5_s','raw_xy_bad','frames','missed','reason']])
if __name__=='__main__':report()


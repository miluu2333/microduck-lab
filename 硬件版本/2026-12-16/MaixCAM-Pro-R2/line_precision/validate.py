"""Compare reference control and closed-loop replay. All simulation, never a device."""
from bench import HERE,plant,arena,np,sys,time,json
from precision_lap import PrecisionLap

CASES=dict(exact=(0.,0.,0), mild=(.5,.10,1), medium=(1.,.25,2), challenge=(2.,.5,2))

def validate(form,case):
    pos,yaw,lag=CASES[case]
    key=case+'_'+form
    t0=time.monotonic()
    b=plant.make_plant('ft',form)
    c=PrecisionLap(b,record_actions=case=='exact',noise_mm=pos,yaw_noise_deg=yaw,delay_steps=lag)
    crossing_progress=None
    while not c.done:
        s=c.step()
        if c.complete and crossing_progress is None:
            crossing_progress=c.progress_m
    tr=np.array(c.trace)
    assert np.allclose(np.diff(tr[:,0]),.005,atol=1e-10,rtol=0)
    err=1000*arena.track_error(tr[:,1],tr[:,2])
    assert np.array_equal(err,tr[:,4]) and max(abs(err))==c.max_mm
    n=c.lap_samples or len(tr)
    if case=='exact':
        k='servo4_walk' if form=='walk' else 'servo0_roll'
        q=np.array(c.actions)
        np.savez_compressed(HERE/(key+'_target.npz'),target_rad=q,joint_names=b.names)
        np.testing.assert_array_equal(q[:n-1],np.load(HERE/(k+'_target.npz'))['target_rad'])
        np.testing.assert_array_equal(tr[:n,:4],np.load(HERE/(k+'.npz'))['txyz'])
    np.savez_compressed(HERE/(key+'.npz'),trace=tr,columns=c.columns)
    if case=='exact':
        np.savetxt(HERE/(key+'.csv'),tr,delimiter=',',fmt='%.12g',header=','.join(c.columns),comments='')
    tail=tr[n-1:]
    steady=tr[-801:]
    metrics=dict(form=form,case=case,noise_mm=pos,yaw_noise_deg=yaw,lag_steps=lag,seed=812,
        complete=c.complete,lap_seconds=c.lap_seconds,lap_samples=c.lap_samples,lap_length_m=arena.LAP_LENGTH,
        projected_travel_m=crossing_progress,lap_max_mm=c.lap_peak_mm,lap_rms_mm=c.lap_rms_mm,
        lap_peak_time_s=float(tr[np.argmax(abs(err[:n])),0]),lap_exceed=int(np.sum(abs(err[:n])>5.)),
        lap_pass=c.complete and c.lap_peak_mm<=5.,max_roll_deg=float(np.degrees(np.max(abs(tr[:,5])))),
        max_pitch_deg=float(np.degrees(np.max(abs(tr[:,6])))),min_height_mm=float(1000*tr[:,3].min()),
        crossing=tr[n-1].tolist(),final=tr[-1].tolist(),trace_columns=c.columns,
        all_seconds=c.seconds,all_samples=len(tr),all_max_mm=c.max_mm,all_rms_mm=c.rms_mm,
        all_exceed=c.exceed_samples,all_pass=c.success,reason=c.reason,
        stop_peak_home_mm=float(tail[:,-1].max()) if c.complete else None,
        last4s_peak_home_mm=float(steady[:,-1].max()) if c.complete else None,
        last4s_peak_speed_mm_s=float(np.max(np.hypot(steady[:,8],steady[:,9]))*1000) if c.complete else None,
        elapsed_wall_s=time.monotonic()-t0)
    (HERE/(key+'.json')).write_text(json.dumps(metrics,indent=2),encoding='utf8')
    print(key,metrics['reason'],c.lap_seconds,c.lap_peak_mm,c.lap_rms_mm,c.max_mm,metrics['stop_peak_home_mm'],metrics['last4s_peak_speed_mm_s'],flush=True)
    b.close()

if __name__=='__main__':
    for case in sys.argv[2:] or ['exact']:
        validate(sys.argv[1],case)

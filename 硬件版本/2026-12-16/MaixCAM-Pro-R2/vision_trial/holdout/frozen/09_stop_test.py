from bench import *
from precision_stop import PrecisionStop

SCENARIOS={
    'exact':(812,0.,0.,0,(0.,0.),0.,0.),
    'mild':(812,.5,.1,1,(0.,0.),0.,0.),
    'medium':(812,1.,.25,2,(0.,0.),0.,0.),
    'challenge':(812,2.,.5,2,(0.,0.),0.,0.),
    'biasA':(932,1.,.25,2,(.65,-.5),.1,3.),
    'biasB':(1207,2.,.5,2,(-.65,.5),-.1,3.),
    'biasC':(309,1.,.25,1,(-.65,-.5),.1,3.),
    'biasD':(511,2.,.5,2,(.65,.5),-.1,3.),
    'extra':(119,2.,.5,2,(0.,0.),0.,3.)}

def config(name):
    return dict(zip(('seed','noise_mm','yaw_noise_deg','delay_steps','bias_mm','yaw_bias_deg','speed_noise_mm_s'),SCENARIOS[name]))

def report(c):
    tr=np.asarray(c.trace)
    assert np.allclose(np.diff(tr[:,0]),.005,rtol=0,atol=1e-10)
    err=1000*arena.track_error(*tr[:,1:3].T)
    assert np.array_equal(err,tr[:,4]) and np.max(np.abs(err))==c.max_mm
    if c.complete:
        n=c.lap_samples
        assert tr[n-5,1]<0<=tr[n-1,1] and abs(tr[n-1,2])<.25
        assert np.unwrap(tr[:n,7])[-1]>math.tau-.48
        arc=np.unwrap([projection(x,y)[0] for x,y in tr[:n,1:3]],period=L)
        assert arc[-1]-arc[0]>=L-1e-10
    fields=('complete','lap_samples','lap_seconds','lap_peak_mm','lap_rms_mm','max_mm','rms_mm','exceed_samples',
            'seconds','line_pass','stop_peak_mm','stop_mm','last4_speed_mm_s','stop_pass','success','reason')
    return dict(**{k:getattr(c,k) for k in fields},progress_m=c.progress_m,winding=c.winding,
        events=c.control.events,last_pose=tr[-1].tolist(),peak_time_s=float(tr[np.argmax(np.abs(err)),0]),
        peak_roll_deg=float(np.max(abs(tr[:,5]))*180/math.pi),peak_pitch_deg=float(np.max(abs(tr[:,6]))*180/math.pi),
        samples=len(tr),lap_length_m=L)

def trial(form,profile,name,folder='tests'):
    target=HERE/folder
    target.mkdir(exist_ok=True)
    key=profile+'_'+form+'_'+name
    t0=time.monotonic()
    b=plant.make_plant('ft',form)
    cfg=config(name)
    c=PrecisionStop(b,profile=profile,record_actions=name=='exact',**cfg)
    while not c.done:c.step()
    result={**report(c),'form':form,'profile':profile,'case':name,**cfg,'elapsed_wall_s':time.monotonic()-t0}
    (target/(key+'.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
    print(key,c.reason,c.lap_seconds,c.max_mm,c.stop_peak_mm,c.stop_mm,c.last4_speed_mm_s,c.control.events,flush=True)
    np.savez_compressed(target/(key+'.npz'),trace=c.trace,columns=c.columns)
    if name=='exact':
        np.savetxt(target/(key+'.csv'),c.trace,delimiter=',',fmt='%.12g',header=','.join(c.columns),comments='')
        np.savez_compressed(target/(key+'_target.npz'),joint_names=b.names,target_rad=c.actions)
    b.close()
    return result

if __name__=='__main__':
    form,profile,folder=sys.argv[1:4]
    for name in sys.argv[4:] or SCENARIOS:trial(form,profile,name,folder)

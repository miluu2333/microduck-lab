"""Independent BAM/MuJoCo replay of the 200 Hz reference angles. No copied poses."""
from bench import *
import mujoco as mj

def replay(tag,form,folder="tests"):
    key=folder+'/'+tag+'_'+form+'_exact'
    ref=np.load(HERE/(key+'_target.npz'))
    data=np.load(HERE/(key+'.npz'))
    b=plant.make_plant('ft',form)
    assert np.array_equal(ref['joint_names'],b.names)
    m,d=b.m,b.d
    lo,hi=m.jnt_range[m.actuator_trnid[:,0]].T
    targets=ref['target_rad']
    assert len(targets)==len(data['trace'][:,:4])-1 and np.isfinite(targets).all()
    assert (targets>=lo).all() and (targets<=hi).all()
    passive=[i for i in range(m.njnt) if m.joint(i).name.startswith('passive_')]
    wa=m.jnt_qposadr[passive]
    err=[]
    path=[]
    wheels=[]
    actual=[]
    def read():
        x,y,z=d.qpos[:3]
        path.append([d.time,x,y,z])
        ydist=math.hypot(max(0.,abs(x)-H),y-R)
        err.append(1000*(ydist-R))
        wheels.append(d.qpos[wa].copy())
        actual.append(d.qpos[b.q].copy())
    read()
    for k,action in enumerate(targets):
        b.bam.q_target[:]=action
        b.bam.update()
        mj.mj_step(m,d)
        if k%4==3:
            mj.mj_forward(m,d)
            assert d.qpos[2]>=.075 and d.xmat[b.base,8]>=.5 and not np.any(d.warning.number)
        read()
    drift=np.max(np.abs(np.asarray(path)-data['trace'][:,:4]),axis=0)
    np.testing.assert_allclose(path,data['trace'][:,:4],atol=1e-12,rtol=0.)
    np.testing.assert_allclose(err,data['trace'][:,4],atol=1e-10,rtol=0.)
    wh=np.asarray(wheels)
    report=dict(key=key,count=len(err),seconds=float(d.time),peak_mm=max(abs(v) for v in err),
        rms_mm=float(np.sqrt(np.mean(np.square(err)))),max_replay_delta_txyz=drift.tolist(),
        wheel_joint_names=[m.joint(i).name for i in passive],wheel_revolutions=(wh[-1]/math.tau).tolist(),
        wheel_total_revolutions=(np.abs(np.diff(wh,axis=0)).sum(axis=0)/math.tau).tolist(),
        peak_joint_speed_rad_s=float(np.max(np.abs(np.diff(actual,axis=0)))/.005),
        peak_reference_speed_rad_s=float(np.max(np.abs(np.diff(targets,axis=0)))/.005),
        peak_abs_joint_tracking_error_rad=float(np.max(np.abs(np.array(actual[:-1])-targets))))
    (HERE/(key+'_replay.txt')).write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report,flush=True)
    b.close()
if __name__=='__main__':replay(*sys.argv[1:])

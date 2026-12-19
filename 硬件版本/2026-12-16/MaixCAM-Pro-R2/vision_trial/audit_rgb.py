"""Verify raw samples, independently recompute scores and replay motor actions."""
from common import *

def verify(name):
    blob=np.load(HERE/(name+'.npz'))
    metrics=json.loads((HERE/(name+'.json')).read_text(encoding='utf8'))
    t,x,y,z,err,roll,pitch,yaw,vx,vy,home=blob['trace'].T
    raw=1000*(np.hypot(np.maximum(abs(x)-arena.HALF,0),y-arena.RADIUS)-arena.RADIUS)
    assert t[0]==0 and x[0]==0 and y[0]==0 and yaw[0]==0
    np.testing.assert_allclose(np.diff(t),.005,rtol=0.,atol=1e-10)
    np.testing.assert_allclose(raw,err,rtol=0.,atol=1e-10)
    np.testing.assert_allclose(home,1000*np.hypot(x,y),rtol=0.,atol=1e-9)
    n=metrics['lap_samples']
    if not n:raise AssertionError('No full lap')
    assert np.unwrap(yaw[:n])[-1]>math.tau-.48 and x[n-5]<0<=x[n-1] and abs(y[n-1])<.25
    arc=np.unwrap([projection(a,b)[0] for a,b in zip(x[:n],y[:n])],period=L)[-1]
    assert arc>=L-1e-10
    assert metrics['processed']==(len(t)-2)//metrics['period']+1
    vis=blob['vision']
    assert len(vis)==metrics['located']
    assert len(vis)+metrics['dropped']==metrics['processed']
    stats=dict(key=name,points=len(t),lap_m=float(arc),heading_rad=float(np.unwrap(yaw[:n])[-1]),
        peak_mm=float(np.max(np.abs(err))),rms_mm=float(np.sqrt(np.mean(err**2))),
        lap_rms_mm=float(np.sqrt(np.mean(err[:n]**2))),parking_mm=float(home[n-1:].max()),
        last4_speed_mm_s=float(np.max(1000*np.hypot(vx[-801:],vy[-801:]))),
        minimum_visible_lane_edges=int(min(vis[:,4])),minimum_visible_tile_edges=int(min(vis[:,5])))
    good=stats['peak_mm']<=5. and stats['parking_mm']<=5. and stats['last4_speed_mm_s']<5.
    assert good==metrics['success']
    stats['passed']=good
    # No state reconstruction. Only saved fourteen-axis commands drive this new plant.
    b=plant.make_plant('ft',metrics['form'])
    assert np.array_equal(b.names,blob['joint_names'])
    targets=blob['target_rad']
    assert targets.shape==(len(t)-1,14)
    lo,hi=b.m.jnt_range[b.m.actuator_trnid[:,0]].T
    assert np.all((lo<=targets)&(targets<=hi))
    wheels=[i for i in range(b.m.njnt) if b.m.joint(i).name.startswith('passive_')]
    wa=b.m.jnt_qposadr[wheels]
    photos=dict(zip(blob['frame_step'],blob['rgb']))
    deviations=[]
    for i,command in enumerate(targets):
        if i in photos:
            s=b.state()
            frame=arena.camera(s['x'],s['y'],s['yaw'],s['pan'],s['tilt'])
            if 'jpeg' in name:
                frame=cv2.imdecode(np.frombuffer(arena.jpg(frame,quality=82),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
            if name.startswith('loss_') and (i//metrics['period'])%47==17:
                frame=np.zeros_like(frame)
            np.testing.assert_array_equal(frame,photos[i])
        b.bam.q_target[:]=command
        b.bam.update()
        mj.mj_step(b.m,b.d)
        if i%4==3:mj.mj_forward(b.m,b.d)
        deviations.append([b.d.time-t[i+1],b.d.qpos[0]-x[i+1],b.d.qpos[1]-y[i+1],b.d.qpos[2]-z[i+1]])
    drift=np.max(np.abs(np.array(deviations)),axis=0)
    assert max(drift)<1.e-12
    stats.update(max_replay_delta_txyz=drift.tolist(),exact_rgb_frames=len(photos),wheel_revolutions=(b.d.qpos[wa]/math.tau).tolist())
    b.close()
    print(stats,flush=True)
    (HERE/(name+'.audit.json')).write_text(json.dumps(stats,indent=2),encoding='utf8')
    return stats

if __name__=='__main__':
    for name in sys.argv[1:]:verify(name)


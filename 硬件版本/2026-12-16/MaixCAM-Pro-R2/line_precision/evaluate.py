from steering import *

def candidate(form,cfg,tag,cap=350):
    b=plant.make_plant('ft',form)
    p=Steer(b,**cfg)
    with p.applied():
        m,path,e,a=run(b,lambda s:(.12,0.,0.,0.),cap=cap,tag=tag)
    tr=np.asarray(p.trace)
    q=np.asarray(p.actions)
    lo,hi=b.m.jnt_range[b.m.actuator_trnid[:,0]].T
    assert q.shape==(len(e)-1,14) and (q>=lo).all() and (q<=hi).all()
    m.update(max_roll_deg=float(np.max(np.abs(tr[:,1]))*180/math.pi),
        max_pitch_deg=float(np.max(np.abs(tr[:,2]))*180/math.pi),
        min_base_height_mm=float(path[:,3].min()*1000),max_base_height_mm=float(path[:,3].max()*1000),
        flight_samples=int(np.sum(tr[:,9]==0)),config=cfg,
        mode="200 Hz joint references override the stock ONNX target before each BAM update",
        target_file=tag+'_'+form+'_target.npz')
    np.savez_compressed(HERE/m['target_file'],target_rad=q,pose=tr,aux=np.asarray(p.log),joint_names=b.names,
        pose_columns=['t','roll','pitch','yaw','de','longitudinal_v','roll_rate','pitch_rate','yaw_rate','ncon'],
        aux_columns=['filtered_error','heading_error','speed','feedforward_rate','steering'])
    (HERE/(tag+'_'+form+'.json')).write_text(json.dumps(m,indent=2),encoding='utf8')
    print(json.dumps(m),flush=True)
    b.close()
    return m
if __name__=='__main__':
    form=sys.argv[1]
    cfg=dict(channel='bias',rate_ff=1.2,kp=10.,kd=.15,gain=1.5,cross=50.) if form=='roll' else dict(channel='flat',rate_ff=.12,gain=.35,cross=22.)
    candidate(form,{**BASE,**cfg},'servo0')

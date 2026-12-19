import os,sys,math,json,argparse,tempfile
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import mujoco as mj
from integrated import vision,unity
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import probe
from bam.model import load_model
from bam.mujoco import MujocoController
rp=probe.rp
source=HERE.parents[1]/'unity_track/unity_track0_lap.npz'

def setup(mu,drag):
    assembly=probe.assembly
    orig=assembly.MICRODUCK_WALK_XML
    try:
        assembly.MICRODUCK_WALK_XML=probe.SCENE
        spec=assembly.build_robot_spec()
    finally: assembly.MICRODUCK_WALK_XML=orig
    for g in list(spec.worldbody.geoms):
        if g.type==mj.mjtGeom.mjGEOM_PLANE: spec.delete(g)
    lap=unity.load_lap(source)
    h=lap.height[::2,::2]; ny,nx=h.shape; half=lap.step*np.array([nx-1,ny-1])
    spec.add_hfield(name='track',nrow=ny,ncol=nx,size=[*half,.16,.06],userdata=(h/.16).ravel().tolist())
    spec.worldbody.add_geom(name='track',type=mj.mjtGeom.mjGEOM_HFIELD,hfieldname='track',pos=[*(lap.origin+half),0],friction=[mu,.005,.0001])
    motor=load_model(str(probe.HD));motor.actuator.kp=5.;motor.actuator.vin=6.;motor.actuator.max_current=None
    limit=6*motor.kt.value/motor.R.value
    names=[]
    for act in spec.actuators:
        target=act.target; name=target.name if hasattr(target,'name') else str(target)
        if name.startswith('passive_'):continue
        names.append(act.name);act.set_to_motor();act.forcelimited=True;act.forcerange=(-limit,limit);act.ctrllimited=False;act.gear=[1.,0,0,0,0,0]
        j=spec.joint(name);j.damping=np.zeros((3,1));j.frictionloss=0.;j.solref_friction=rp.BAM_STIFF_SOLREF_FRICTION;j.solimp_friction=rp.BAM_STIFF_SOLIMP_FRICTION
    m=spec.compile();m.opt.timestep=.005;d=mj.MjData(m)
    b=MujocoController(motor,names,m,d,vin_drop_resistance=.1,vin_min=5.4)
    wheels=[i for i in range(m.njnt) if m.joint(i).name.startswith('passive_')]; assert len(wheels)==4 and len(names)==14
    m.dof_frictionloss[m.jnt_dofadr[wheels]]=drag
    for i in range(m.ngeom):
        if m.body(m.geom_bodyid[i]).name.startswith('tire'):m.geom_friction[i,0]=mu
    assert m.nhfield==1 and not (m.geom_type==mj.mjtGeom.mjGEOM_PLANE).any()
    p=rp.PolicyInference(m,d,str(probe.ONNX),bam_ctrl=b,use_projected_gravity=True,new_cmd_obs=True,action_scale=.8)
    assert names==p.walking_session.get_modelmeta().custom_metadata_map['joint_names'].split(',')
    return m,d,b,p,lap

def actor(weights,obs):
    a=(obs-weights['obs_normalizer._mean'])/(weights['obs_normalizer._std']+1e-2)
    for k in (0,2,4,6):
        a=a@weights[f'mlp.{k}.weight'].T+weights[f'mlp.{k}.bias']
        if k!=6:a=np.where(a<0,np.expm1(np.minimum(a,0)),a)
    return a.reshape(-1).astype(np.float32)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('weights',type=Path);parser.add_argument('--mu',type=float,default=.3);parser.add_argument('--drag',type=float,default=.0015);parser.add_argument('--seconds',type=int,default=30);parser.add_argument('--drive',type=float,default=.6);parser.add_argument('--cp',type=int,default=0);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    m,d,b,p,lap=setup(args.mu,args.drag); w=vision.TrackWorld.from_npz(source); sensor=vision.VisionSensor(w,1,latency_range=(0,0)); weights=dict(np.load(args.weights));route=lap.route; start=int(lap.checkpoint_indices[args.cp]); i=start
    x,y,z=route[i]; yaw=math.atan2(*(route[(i+7)%len(route)]-route[i])[[1,0]])
    d.qpos[:7]=[x,y,z+.1385,math.cos(yaw/2),0,0,math.sin(yaw/2)]; d.qpos[p.joint_qpos_indices]=p.default_pose
    b.reset();b.q_target[:]=p.default_pose;mj.mj_forward(m,d);rows=[];reason='time_limit';frames=0;bad=0
    indices=np.arange(-12,13);s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([route,route[0]])[:,:2],axis=0),axis=1))]
    for k in range(args.seconds*50):
        if k%2==0:
            v=sensor.step([[*d.qpos[:2],probe.heading(d)]],push=min(k*.02,args.drive));frames+=1;bad+=int(not v['valid'][0]);p.command[:3]=v['command'][0]
        a=actor(weights,p.get_observations());p.last_action=a.copy();assert np.isfinite(a).all()
        for _ in range(4):b.update();mj.mj_step(m,d)
        p.apply_action(a);mj.mj_forward(m,d)
        x,y,z=d.qpos[:3]; on=bool(w.sample(x,y)[2]);fall=bool(z-w.height_at(x,y)<.075 or d.xmat[p.trunk_base_id,8]<.5)
        i+=int(indices[np.argmin(np.linalg.norm(route[(i+indices)%len(route),:2]-[x,y],axis=1))]); progress=s[i%len(route)]+(i//len(route))*s[-1]-s[start]
        rows.append([d.time,x,y,z,probe.heading(d),*p.command[:3],v['valid'][0],fall,on,progress]);
        if fall or not on:reason='fall' if fall else 'off_road';break
        if int(v['lost'][0])>=30:reason='lost_1.2s';break
        if k>=200 and progress-rows[-200][-1]<.02:reason='stalled';break
        if progress>=s[-1]:reason='needs_judge';break
        if k%100==0:print(k,round(progress,3),bad,flush=True)
    report=dict(weights=str(args.weights),mu=args.mu,drag=args.drag,drive=args.drive,start_cp=args.cp,seconds=round(d.time,3),reason=reason,route_progress_m=round(float(progress),4),avg_progress_mps=round(float(progress/d.time),4),frames=frames,invalid=bad,source='Unity track0 raster and heightfield, stabilized synthetic camera, CPU MuJoCo, not a certified lap')
    args.out.write_text(json.dumps(report,indent=2),encoding='utf8'); np.savez_compressed(args.out.with_suffix('.npz'),trace=np.array(rows));print(report)
if __name__=='__main__':main()

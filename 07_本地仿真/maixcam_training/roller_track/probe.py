"""CPU-only MuJoCo probe. No hardware I/O or training. Run with .venv312."""
import json, math, sys, tempfile
from pathlib import Path
import numpy as np
import mujoco as mj
from bam.model import load_model

HERE = Path(__file__).resolve().parent
TRAIN, SIM, DUCK = HERE.parents[:3]
sys.path[:0] = list(map(str, (SIM, TRAIN, TRAIN/'unity_track')))
import run_policy as rp
import assembly_model as assembly
import vision

SCENE = DUCK/'01_官方仓库/microduck_rl'/rp.MICRODUCK_ROLLERS_XML
HD = DUCK/'12_复刻参考/microduck-replica/software/training/src/mjlab_microduck/robot/hd1910/1910_m6.json'
ONNX = DUCK/'04_预训练策略/roller.onnx'
DT = .02

def setup(rear, hd):
    if hd:
        motor = load_model(str(HD))
        motor.actuator.kp, motor.actuator.vin, motor.actuator.max_current = 5., 6., None
    else:
        motor = rp.load_bam_model(200., 7.4, None)
    with tempfile.TemporaryDirectory() as tmp:
        scene = SCENE
        if rear:
            original = assembly.MICRODUCK_WALK_XML
            try:
                assembly.MICRODUCK_WALK_XML = SCENE
                spec = assembly.build_robot_spec()
            finally:
                assembly.MICRODUCK_WALK_XML = original
            spec.meshdir = str(SCENE.parent / spec.meshdir)
            scene = Path(tmp)/'rear.xml'
            spec.compile()
            spec.to_file(str(scene))
        m,d,b,names = rp.load_mujoco_with_bam(str(scene), motor, .005, .1, 5.4 if hd else 6.)
    wheels = [j for j in range(m.njnt) if m.joint(j).name.startswith('passive_')]
    assert len(wheels)==4 and m.nu==14
    m.dof_frictionloss[m.jnt_dofadr[wheels]] = .003
    p = rp.PolicyInference(m,d,str(ONNX),bam_ctrl=b,use_projected_gravity=True,new_cmd_obs=True)
    meta = p.walking_session.get_modelmeta().custom_metadata_map
    assert names == meta['joint_names'].split(',') and meta['task_id']=='Mjlab-Velocity-Swizzle-MicroDuck'
    assert np.allclose(p.default_pose, np.fromstring(meta['default_joint_pos'],sep=','),atol=.00051)
    return m,d,b,p


def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))


def heading(d):
    w,x,y,z = d.qpos[3:7]
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))


def run(sim, case, scale, lag, drive=.35, initial_y=0., curvature=0.):
    m,d,b,p = sim
    # BAM updates these model fields in place; mj_resetData only resets MjData.
    m.dof_frictionloss[b.dof_indexes] = 0.
    m.dof_damping[b.dof_indexes] = 0.
    mj.mj_resetData(m,d)
    d.qpos[:7] = [0,0,.1385,1,0,0,0]
    d.qpos[1] = initial_y
    d.qpos[p.joint_qpos_indices] = p.default_pose
    b.reset()
    b.q_target[:] = p.default_pose
    p.last_action.fill(0)
    p.action_scale = scale
    mj.mj_forward(m,d)
    rows = []
    visual_err = missed = lost = 0
    fallen = False
    for k in range(300):
        t = k*DT
        yaw = heading(d)
        goal = math.radians({'left':15,'right':-15}.get(case,0)) if k>=100 else 0.
        err = wrap(goal-yaw)
        push = 0. if case=='stand' else min(drive,t)
        if case=='coast' and k>=150:
            push = max(0., drive-(k-149)*DT)
        if case=='vision':
            if k%2==0:
                frame = vision.road_image(*d.qpos[:2],yaw,curvature)
                reading = vision.bearing(frame)
                if reading is None:
                    lost += 1
                    missed += 1
                else:
                    missed = 0
                    visual_err = .6*visual_err+.4*reading
            if missed>=3:
                push = visual_err = 0.
            err = visual_err
        p.command[:3] = [push,0.,np.clip(err,-.5,.5)]
        action = p.infer()
        assert np.isfinite(action).all()
        for sub in range(4):
            if sub==0 and lag==0:
                p.apply_action(action)
            b.update()
            mj.mj_step(m,d)
        if lag==1:
            p.apply_action(action)
        mj.mj_forward(m,d)
        rows.append([d.time,*d.qpos[:3],math.degrees(heading(d)),push,float(p.command[2])])
        if d.qpos[2]<.075 or d.xmat[p.trunk_base_id,8]<.5:
            fallen=True
            break
    a = np.array(rows)
    summary = dict(case=case,scale=scale,time_s=round(d.time,2),fell=fallen,
                   x_m=round(a[-1,1],3),y_m=round(a[-1,2],3),yaw_deg=round(a[-1,4],2))
    if not fallen:
        summary.update(yaw2_deg=round(a[99,4],2),yaw3_deg=round(a[149,4],2),
                       last1s_mae_deg=round(np.mean(np.abs((a[-50:,4]-math.degrees(goal)+180)%360-180)),2),
                       speed_2to3=round(np.linalg.norm(a[149,1:3]-a[99,1:3]),3),
                       displacement_3to6=round(np.linalg.norm(a[-1,1:3]-a[149,1:3]),3),
                       speed_5to6=round(np.linalg.norm(a[-1,1:3]-a[249,1:3]),3))
    if case=='vision':
        summary.pop('last1s_mae_deg',None)
        summary['missed_frames']=lost
    return summary,a


def main():
    results=[]
    traces={}
    for name,rear,hd in [('stock',False,False),('rear',True,False),('rear_hd',True,True)]:
        sim=setup(rear,hd)
        for scale in [.8,1.]:
            for case in ('stand','straight','left','right','coast'):
                r,a=run(sim,case,scale,int(hd))
                r.update(model=name,mass_g=round(sim[0].body_mass.sum()*1000,2))
                traces[f'{name}_{scale}_{case}']=a
                results.append(r)
                print(name,r,flush=True)
    (HERE/'baseline.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    np.savez_compressed(HERE/'baseline.npz',**traces)

if __name__=='__main__':
    main()



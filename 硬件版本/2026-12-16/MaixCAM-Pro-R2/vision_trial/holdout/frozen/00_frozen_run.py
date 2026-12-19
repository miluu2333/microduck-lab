"""One-shot, prospectively frozen pixel-to-actuator validation. No hardware."""
from pathlib import Path
import sys,os,datetime,hashlib,json,traceback
from dataclasses import asdict
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
DEV=HERE.parent
sys.path.insert(0,str(DEV))
import queue_bridge as q, ablation,visual_run,bench_act,locomotion
from protocol import HELD
q.cv2.setNumThreads(1)
SEEDS=(134729,281063,574817,970319)
FORMS={'walk':'walkhip2','roll':'mean'}
CONFIG=HERE/'protocol.json'
RESULTS=HERE/'runs'
FROZEN=HERE/'frozen'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def record():
    assert set(SEEDS).isdisjoint(x[0] for x in HELD.values())
    assert len(set(SEEDS))==4 and set(SEEDS).isdisjoint((914,511,1207))
    paths=[Path(__file__).resolve(),bench_act.CAL,locomotion.HD,locomotion.ROLLER_XML]
    for root,files in (
        (DEV,'queue_bridge.py common.py visual_run.py pixels.py odometry.py ablation.py'),
        (q.OLD,'precision_lap.py precision_stop.py stop_test.py'),
        (q.ROBUST,'candidates.py control.py delay.py protocol.py'),
        (q.ROBUST.parent,'bench_act.py'),
        (q.APP,'duck_env.py arena.py plant.py senses.py locomotion.py physics/ft_fit/compare.py physics/ft_fit/geometry.json physics/pivot.py'),
        (locomotion.TRAIN,'scene_maixcam.xml assembly_model.py')):
        paths.extend(root/f for f in files.split())
    hashes={p.as_posix():digest(p) for p in paths}
    refs={}
    opt=dict(alpha=.60,beta=1.30,gamma=.65,tilt_prior=.0018,codec=True)
    for f,p in FORMS.items():
        src=DEV/f'queue_{p}_mix6_914_fusion_jpeg_{f}.json'
        base=json.loads(src.read_text())
        assert base['options']==opt and base['transport']['settings']==asdict(q.PLANS[p])
        refs[f]=dict(plan=p,params=asdict(q.PLANS[p]),development_sha256=digest(src))
    return dict(rng='numpy.default_rng',seeds=SEEDS,reserved_rl=[x[0] for x in HELD.values()],
        paired_forms=refs,development_seed=914,vision='fusion_jpeg',options=opt,
        gyro_rad_s=.003,accel_m_s2=.02,head_rad=.0005,jpeg_quality=82,rgb_hz=10,
        mode='mix6',transport_seed_offset=982021,transport_ms=[5,10],probability=[.8,.2],
        hz=75,quantization=4096,physics_dt=.005,profile='standard',lap_m=q.L,
        qualify=['original full directional lap','max |lateral| entire trace <=5 mm',
                 'max radius from FIRST valid 5ms crossing through stop <=5 mm',
                 'last 4s every sample planar speed <5 mm/s','count all failures, no tuning, no replacement'],
        versions=dict(python=sys.version,numpy=q.np.__version__,opencv=q.cv2.__version__,mujoco=q.mj.__version__),
        sha256=hashes)

def freeze():
    assert not CONFIG.exists() and not RESULTS.exists()
    r=record()
    FROZEN.mkdir(exist_ok=False)
    for name in r['sha256']:
        src=Path(name)
        if src.suffix=='.py':
            dest=FROZEN/(str(len(list(FROZEN.iterdir()))).zfill(2)+'_'+src.name)
            dest.write_bytes(src.read_bytes())
    RESULTS.mkdir(exist_ok=False)
    with CONFIG.open('x',encoding='utf8') as fp:
        json.dump(dict(frozen_at=datetime.datetime.now().astimezone().isoformat(),protocol=r),fp,indent=2,ensure_ascii=False)
    print('Frozen',digest(CONFIG),flush=True)

def verify():
    actual=json.loads(json.dumps(record()))
    assert actual==json.loads(CONFIG.read_text(encoding='utf8'))['protocol'], 'Frozen inputs changed'
    return digest(CONFIG)

def run(form):
    plan=FORMS[form]
    q.HERE=visual_run.HERE=RESULTS   # only redirect output file locations
    for seed in SEEDS:
        identity=verify()
        key=f'queue_{plan}_mix6_{seed}_fusion_jpeg_{form}'
        with (RESULTS/(key+'.started')).open('x') as f:
            f.write(identity+' '+datetime.datetime.now().astimezone().isoformat()+'\n')
        print('START',key,flush=True)
        try:
            m=q.exercise(form,plan,'mix6',seed,'fusion_jpeg')
            print('FINISHED',key,m['reason'],m['transport']['passed'],flush=True)
        except Exception:
            (RESULTS/(key+'.error')).write_text(traceback.format_exc(),encoding='utf8')
            traceback.print_exc()
    verify()

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='check':print(verify())
    else:run(sys.argv[1])

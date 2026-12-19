"""Offline roller tuning. Reuse the private 7.4 V plant, identical sensor and scoring code."""
import volts as v
import sys,os,traceback,json,math
from dataclasses import replace,asdict
from pathlib import Path
v.init()
import duck_env,precision_lap
assert Path(precision_lap.__file__).parent==v.HOME
import queue_bridge as q,bench_act,locomotion
from candidates import PLANS
from protocol import HELD
HOME=v.HOME
INITIAL=PLANS['mean']
SEEDS=(320773,606439,767197,884231)
assert not set(SEEDS)&{x[0] for x in HELD.values()}
ALLOWED={'amp','lift','steer','hz','gait_phase','brake','slow','window','lead','pitch','phase'}
q.cv2.setNumThreads(1)
if os.name=='nt':
    assert v.kernel.GetPriorityClass(v.cur)==0x40
LOCK=HOME/'sealed.json'

def files():
    deps=list(map(Path,v.environment()['files']))
    deps+= [Path(__file__).resolve(),v.HOME/'protocol.json',bench_act.CAL,locomotion.HD,locomotion.ROLLER_XML,
        locomotion.TRAIN/'scene_maixcam.xml',locomotion.TRAIN/'assembly_model.py',
        v.ROOT/'actuation/bench_act.py',v.MODEL/'stop_test.py',
        v.APP/'physics/ft_fit/compare.py',v.APP/'senses.py']
    return {str(k):v.sha(k) for k in deps}
def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))
def file(series,seed):
    return HOME/series/'740'/f'queue_mean_mix6_{seed}_fusion_jpeg_roll.json'
def start(series,seed,settings,lock=None):
    p=file(series,seed)
    assert p.resolve().is_relative_to(HOME.resolve())
    p.parent.mkdir(exist_ok=True,parents=True)
    PLANS['mean']=replace(INITIAL,**settings)
    v.write(p.with_suffix('.started.json'),dict(at=v.stamp(),series=series,seed=seed,
        plan=asdict(PLANS['mean']),locked=lock,files=files(),priority='idle',opencv_threads=q.cv2.getNumThreads()))
    print('START',series,seed,settings,flush=True)
    try:
        v.runner(7.40,'roll',seed,series=series)
        m=read(p)
        assert m['transport']['settings']==asdict(PLANS['mean'])
        print('END',series,seed,m['reason'],m['seconds'],m['max_mm'],m['transport'].get('peak_radius_5ms_mm'),m['stop_mm'],flush=True)
    except Exception:
        p.with_suffix('.error').write_text(traceback.format_exc(),encoding='utf8')
        raise
    finally:
        PLANS['mean']=INITIAL
def dev(tag,seed,*kwargs):
    assert not LOCK.exists() and tag.isalnum()
    seed=int(seed)
    assert seed not in SEEDS
    profile={}
    for pair in kwargs:
        k,num=pair.split('=')
        assert k in ALLOWED
        profile[k]=int(num) if k=='window' else float(num)
    start('dev/'+tag,seed,profile)
def seal(tag):
    assert tag.isalnum()
    p=file('dev/'+tag,914)
    m=read(p)
    assert m['transport']['passed'] and m['complete'] and m['max_mm']<=5.
    record=read(p.with_suffix('.started.json'))
    assert record['files']==files()
    d=dict(at=v.stamp(),voltage=7.4,form='roll',original=asdict(INITIAL),candidate=tag,
          settings=m['transport']['settings'],seeds=SEEDS,source_sha=v.sha(p),
          options=m['options'],transport='mix6',visual='fusion_jpeg',files=files(),
          gate=['original full directed lap','maximum absolute lateral from start through stop <= 5 mm',
                'radius from first actual 5 ms crossing to end <= 5 mm','peak final 4 s speed < 5 mm/s',
                'all four count, with no substitutions or retuning'])
    v.write(LOCK,d)
    print('sealed',v.sha(LOCK),flush=True)
def hold():
    seal_digest=v.sha(LOCK)
    data=read(LOCK)
    assert tuple(data['seeds'])==SEEDS and data['files']==files()
    for s in SEEDS:
        assert v.sha(LOCK)==seal_digest and files()==data['files']
        try:start('holdout',s,data['settings'],seal_digest)
        except Exception:traceback.print_exc()
    assert v.sha(LOCK)==seal_digest and files()==data['files']
if __name__=='__main__':
    if sys.argv[1]=='dev':dev(*sys.argv[2:])
    elif sys.argv[1]=='seal':seal(sys.argv[2])
    elif sys.argv[1]=='hold':hold()
    else:raise SystemExit('dev TAG SEED key=value ... | seal TAG | hold')

"""Paired supply sensitivity of the frozen 7.40 V roller, seed 914 only."""
import volts as v
import sys,json,traceback,os
from dataclasses import replace,asdict
v.init()
import duck_env,precision_lap
import queue_bridge as q,bench_act,locomotion
from candidates import PLANS
from common import np
q.cv2.setNumThreads(1)
HOME=v.HOME
PARENT=HOME.parent
REFERENCE=PARENT/'dev'/'l17'/'740'
KEY='queue_mean_mix6_914_fusion_jpeg_roll'
MODEL=PARENT/'sealed.json'
SERIES=(740,702,765,725,755)
SEED=914
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def lock():
    assert v.sha(MODEL)=='c46ad096a9881f25fe7de997246201e7d1c5360a15da72e153db72b7efc0f016'
    sealed=read(MODEL)
    assert sealed['files']=={path:v.sha(v.Path(path)) for path in sealed['files']}
    assert asdict(PLANS['mean'])==sealed['original'] or asdict(PLANS['mean'])==sealed['settings']
    PLANS['mean']=replace(PLANS['mean'],**sealed['settings'])
    assert PLANS['mean'].amp==.18 and PLANS['mean'].lift==.17
    prev=(PARENT/'volts.py').read_text(encoding='utf-8-sig')
    expected=prev.replace('ROOT=HOME.parent;VISION','ROOT=HOME.parent.parent;VISION').replace(
            'test_volts=(6.,7.40,7.02,7.65)','test_volts=(7.40,7.02,7.65,7.25,7.55)')
    assert (HOME/'volts.py').read_text(encoding='utf-8-sig').strip()==expected.strip()
    assert tuple(round(100*t) for t in v.test_volts)==SERIES
    if os.name=='nt':assert v.kernel.GetPriorityClass(v.cur)==0x40
    return dict(series=SERIES,fixed_seed=914,source_sha256=v.sha(MODEL),plan=sealed['settings'],setup=v.environment(),
        bench_sha256=v.sha(v.Path(__file__)),audit_sha256=v.sha(HOME/'audit.py'))
def result(code):return HOME/'matched'/str(code)
def equivalent():
    fields=['trace','target_rad','rgb','frame_step','input_frame','vision']
    with np.load(result(740)/(KEY+'.npz')) as a,np.load(REFERENCE/(KEY+'.npz')) as b:
        comp={key:bool(np.array_equal(a[key],b[key])) for key in fields}
    comp['queue']=(result(740)/(KEY+'.queue.csv')).read_bytes()==(REFERENCE/(KEY+'.queue.csv')).read_bytes()
    return comp

def main():
    settings=lock()
    v.write(HOME/'protocol.json',dict(frozen=v.stamp(),**settings))
    root_sha=v.sha(HOME/'protocol.json')
    for code in SERIES:
        assert lock()==settings and root_sha==v.sha(HOME/'protocol.json')
        print('START',code,v.stamp(),flush=True)
        try:
            v.runner(code/100,'roll',SEED,'matched')
            m=read(result(code)/(KEY+'.json'))
            assert m['transport']['settings']==settings['plan']
            print('END',code,m['reason'],m['max_mm'],m['transport'].get('peak_radius_5ms_mm'),flush=True)
            if code==740:
                same=equivalent()
                v.write(HOME/'reproduction.json',same)
                assert all(same.values()),same
        except Exception:
            (HOME/(str(code)+'.error')).write_text(traceback.format_exc(),encoding='utf8')
            if code==740:raise
            traceback.print_exc()
    assert lock()==settings and root_sha==v.sha(HOME/'protocol.json')
if __name__=='__main__':main()

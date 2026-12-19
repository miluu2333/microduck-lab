"""Paired 7.40 V image-calibration trial. Four offline FT rollouts; no hardware access."""
import volts as v
from pathlib import Path
import math,json,os,sys,traceback
from dataclasses import replace,asdict
v.init()
import duck_env,precision_lap
import queue_bridge as q,bench_act,locomotion,pixels,odometry
import numpy as np
HOME=v.HOME
ROOT=HOME.parent
OPT=ROOT/'optical_guard'
sys.path.append(str(OPT))
import fixture as f
assert Path(f.__file__).resolve().parent==OPT
q.cv2.setNumThreads(1)
if os.name=='nt':assert v.kernel.GetPriorityClass(v.cur)==0x40
TRIALS=('uncalibrated','calibrated')
SEED=914
GAIN=1.25
GUESS=(161.5,math.radians(.1),.321)
CAL_SEED=7070
PLANS={'walk':ROOT/'supply_trial/frozen-walk.json','roll':ROOT/'supply_roll/sealed.json'}
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def settings(form):
    obj=read(PLANS[form])
    return (obj['case'] if form=='walk' else obj)['settings']
def prefix(case,form):
    return HOME/case/'740'/f'queue_{v.plan[form]}_mix6_{SEED}_fusion_jpeg_{form}'
def condition():
    extras=[OPT/'check.py',OPT/'fixture.py',Path(__file__).resolve(),bench_act.CAL,locomotion.HD,
            ROOT/'actuation/bench_act.py',*PLANS.values(),v.APP/'physics/ft_fit/compare.py']
    return dict(trials=list(TRIALS),seed=SEED,fixture_seed=CAL_SEED,voltage=7.4,
            guess=list(GUESS),gain=GAIN,shape={k:settings(k) for k in PLANS},
            hashes={str(p):v.sha(p) for p in extras},setup=v.environment(),
            description='original projection, JPEG 82, then 8-bit gain. Fixed error in decoder only. No optional rejection gates. All failures count. 5 ms scan through stop.')
def preflight():
    # Only the simulated calibration board renderer sees the reference camera.
    simulated_board_camera=(q.arena.CX,0.,q.arena.HEIGHT)
    boards=[f.capture(f.board_image(d,simulated_board_camera,CAL_SEED+i),GAIN) for i,d in enumerate(f.DIST)]
    card=f.capture(f.card_image(),GAIN)
    np.savez_compressed(HOME/'fixture_only.npz',boards=boards,card=card)
    estimates,gain,rms,hold=f.calibrate(GUESS,card,boards)
    result=dict(cx=float(estimates[0]),tilt=float(estimates[1]),height=float(estimates[2]),meter=gain,
                fit_rms_px=rms,hold_rms_px=hold,source=v.sha(HOME/'fixture_only.npz'),timestamp=v.stamp())
    v.write(HOME/'estimated.json',result)
    return result
def stage(case,form,cal):
    fresh=case=='calibrated'
    cx,add,h=(cal['cx'],cal['tilt'],cal['height']) if fresh else GUESS
    scale=cal['meter'] if fresh else 1.
    p=prefix(case,form)
    p.parent.mkdir(exist_ok=True,parents=True)
    q.PLANS[v.plan[form]]=replace(q.PLANS[v.plan[form]],**settings(form))
    v.write(p.with_suffix('.start.json'),dict(timestamp=v.stamp(),calibration_sha256=v.sha(HOME/'estimated.json'),
        protocol=v.sha(HOME/'protocol.json'),cx=cx,add_tilt=add,h=h,divisor=scale,settings=settings(form)))
    original=odometry.locate
    assert original is pixels.locate
    index=0
    raw=[];used=[];angles=[]
    def optics(rgb,pan,tilt,prior,**kw):
        # DO NOT read plant, trajectory, scoring fields, target pose or stored data.
        nonlocal index
        exposed=f.radiometry(rgb,GAIN)
        image=f.radiometry(exposed,1./scale) if fresh else exposed
        if index%90==0:
            raw.append(exposed.copy())
            used.append(image.copy())
        angles.append((pan,tilt,tilt+add,*prior))
        index+=1
        oldcx,oldh=pixels.CX,pixels.HEIGHT
        pixels.CX,pixels.HEIGHT=cx,h
        try:
            return original(image,pan,tilt+add,prior,**kw)
        finally:
            pixels.CX,pixels.HEIGHT=oldcx,oldh
    odometry.locate=optics
    print('BEGIN',case,form,v.stamp(),flush=True)
    try:
        v.runner(7.4,form,SEED,series=case)
    except Exception:
        p.with_suffix('.error').write_text(traceback.format_exc(),encoding='utf8')
        raise
    finally:
        odometry.locate=original
        np.savez_compressed(p.with_suffix('.camera.npz'),after_gain=raw,used=used,angles=angles,
            columns=['pan','tilt','calibrated_tilt','prior_x','prior_y','prior_yaw'])
    m=read(p.with_suffix('.json'))
    assert m['transport']['settings']==settings(form)
    assert m['processed']==index
    print('END',case,form,m['reason'],m['max_mm'],m['transport'].get('peak_radius_5ms_mm'),m['processed'],m['dropped'],flush=True)
def main():
    frozen=condition()
    v.write(HOME/'protocol.json',dict(frozen=v.stamp(),**frozen))
    cal=preflight()
    stamp=v.sha(HOME/'protocol.json')
    for case in TRIALS:
        for form in PLANS:
            assert frozen==condition() and stamp==v.sha(HOME/'protocol.json')
            try:stage(case,form,cal)
            except Exception:traceback.print_exc()
    assert frozen==condition() and stamp==v.sha(HOME/'protocol.json')
if __name__=='__main__':main()

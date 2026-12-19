"""Single-CPU closed-loop terminal docking with externally measured anchor."""
import sys
sys.dont_write_bytecode=True
from paths import HERE,LOCAL,configure,PREC,precision_env
CPU=configure() if __name__=='__main__' else None
import argparse,gc,json,time,math
from dataclasses import asdict
import mujoco as mj
import numpy as np
import onnxruntime as ort
from plant import make_plant
from local_home import LocalDock, MeasuredFT, Home
from instrument import Instrument, condition, CASES
from anchor import MissingAnchor
from truth import record_steps, compare_prefix, assess
from run import write_csv, digest, resources as budget

def resources(minfree=1792):
    return budget(minfree)

def replay(robot,commands):
    states=[robot.state()]
    warnings=False
    for command in commands:
        if not command:
            robot.hold()
            continue
        states.append(robot.step(*command))
        warnings=warnings or any(robot.d.warning.number)
        if len(states)%1000==0:
            resources()
    return states,warnings

def terminal(port,home):
    policy=LocalDock(port,home)
    rejected=False
    try:
        while not policy.done:
            before=len(policy.plans)
            try:
                policy.step()
            except MissingAnchor as exc:
                # Stop here. An observation was rejected after a physical control
                # step. Never retry on stale data or use the known simulation pose.
                rejected=True
                policy.stop(str(exc))
            if len(policy.plans)>before:
                resources()
                record=policy.plans[-1]
                print('  action',len(policy.plans),'observation',round(record['before_mm'],3),
                      'expected',round(record['expected_mm'],3),flush=True)
        trace=[dict(time_s=t,x_observed_m=x,y_observed_m=y,yaw_rad=yaw,forward_mm_s=1000*vx,
                    measured_error_mm=distance,phase=phase)
               for t,x,y,yaw,vx,distance,phase in policy.trace]
        result=dict(accepted=policy.success,reason='measured_outside_tolerance'
                if policy.reason=='truth_outside_tolerance' else policy.reason,
                rejected_fix=rejected,zero_ticks=policy.still,stop_mm=policy.stop_mm,
                plus2_mm=policy.after_mm,max_mm=policy.max_mm,plans=policy.plans,
                observed_ticks=len(trace))
        return trace,result
    finally:
        policy.close()

def rejected_assessment(origin,frames,trace):
    if len(frames)!=1+4*(len(trace)+1):
        raise ValueError('wrong time of missing observation')
    for i,r in enumerate(frames):
        if abs(r['time_s']-frames[0]['time_s']-i*.005)>1e-8:
            raise ValueError('invalid clock in rejected run')
        r.update(err_mm=1000*math.hypot(r['x_m']-origin[0],r['y_m']-origin[1]),
                 window=0,relative_s='',distance_from_stop_mm='')
    return dict(physical_frames=len(frames),idle_mm=frames[0]['err_mm'],window_complete=False,
                terminal_unsafe_frames=sum(bool(r['fallen'] or r['warning'] or r['virtual_contact']) for r in frames),
                truth_pass=False,demonstrated=False,cut_at_s=frames[-1]['time_s'])

def run_case(robot,form,case,out):
    key=f'{form}_{case}'
    print('START',key,resources(),flush=True)
    start=time.monotonic()
    cfg=condition(form,case)
    instrument=Instrument(cfg)
    src=PREC/f'ft_{form}_input.json'
    before=robot.state()
    home=Home.acquire(instrument.calibration(robot))
    prefix_data,warnings=replay(robot,json.loads(src.read_bytes())['commands'])
    idle=robot.state()
    instrument.begin_terminal(idle['t'])
    frames=[]
    port=MeasuredFT(robot,lambda:instrument.read(robot))
    with record_steps(robot,frames):
        trace,ending=terminal(port,home)
    if ending['rejected_fix']:
        robot.hold() # sim pause: clear pending intent only, not a physical braking claim
    # Scoring only after all control decisions end.
    prefix=compare_prefix(json.loads(src.read_bytes()),idle,prefix_data,warnings)
    departure=(before['x'],before['y'])
    result=(rejected_assessment(departure,frames,trace) if ending['rejected_fix']
            else assess(departure,frames,trace,prefix,ending))
    if len(instrument.measurements)!=101+len(trace)+int(ending['rejected_fix']):
        raise ValueError('extra sensor reads or missing samples')
    sources=[src,PREC/'fine_return.py',precision_env.APP/'locomotion.py',precision_env.APP/'plant.py',
             precision_env.APP/'physics/ft_fit/compare.py']
    sources += [LOCAL/name for name in ('bootstrap.py','truth.py','local_home.py','sensor.py','run.py')]
    sources += [HERE/name for name in ('paths.py','anchor.py','instrument.py','experiment.py')]
    item=dict(key=key,configuration=asdict(cfg),home=asdict(home),controller=ending,assessment=result,prefix=prefix,
              occlusion_start_s=instrument.drop_at,samples=len(instrument.measurements),
              model=dict(engine='ft',vin_v=float(robot.vin),mass_kg=float(robot.m.body_mass.sum()),
                         dt_s=float(robot.m.opt.timestep),reference_xy_m=departure),
              cpu=CPU,priority='IDLE_PRIORITY_CLASS',thread_limit=1,mujoco=mj.__version__,
              numpy=np.__version__,onnxruntime=ort.__version__,
              source_sha256={path.name:digest(path) for path in sources},
              wall_s=time.monotonic()-start,resources=resources())
    for label,rows in (('anchor',instrument.packets),('fixes',instrument.measurements),
                       ('control',trace),('physics',frames)):
        write_csv(out/f'{key}_{label}.csv',rows)
    (out/f'{key}.json').write_text(json.dumps(item,indent=2,allow_nan=False),encoding='utf8')
    print('END',key,'controller',ending['accepted'],ending['reason'],'truth',result['truth_pass'],
          'peak',result.get('max_mm'),'wall',round(item['wall_s'],1),'s',resources(),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forms',nargs='+',choices=('walk','roll'),default=['walk','roll'])
    parser.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    args=parser.parse_args()
    out=HERE/'runs'
    out.mkdir(exist_ok=True)
    for form in args.forms:
        for sample in range(3):
            status=resources(2410)
            if sample<2:
                time.sleep(1.)
        print('LOAD',form,status,flush=True)
        robot=make_plant('ft',form)
        try:
            for j,case in enumerate(args.cases):
                if j:
                    robot.reset()
                run_case(robot,form,case,out)
                gc.collect()
        finally:
            robot.close()
            del robot
            gc.collect()

if __name__=='__main__':
    main()


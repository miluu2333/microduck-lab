"""Serial, offline FT experiment. Only writes into this directory's runs/."""
import sys
sys.dont_write_bytecode=True
from bootstrap import HERE, PREC, configure, memory, precision_env
CPU = configure() if __name__=='__main__' else None
import argparse, csv, gc, hashlib, json, os, platform, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import mujoco as mj
import onnxruntime as ort
from plant import make_plant
from local_home import Home, MeasuredFT, LocalDock
from sensor import CASES, PositionSource, setup
from truth import record_steps, compare_prefix, assess

def digest(source):
    return hashlib.sha256(source.read_bytes()).hexdigest()

def write_csv(path,rows):
    if rows:
        with path.open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

def resources(minfree=2048):
    data=memory()
    if data['available_mb']<minfree:
        raise MemoryError(f'Insufficient free memory for this task, stopped: {data}')
    if max(data['resident_mb'],data['private_mb'])>640:
        raise MemoryError(f'Process memory budget exceeded, stopped: {data}')
    return data

def terminal(port,home):
    """Inputs only include measured fixes, the measured home, and the physical predictor."""
    control=LocalDock(port,home)
    usage=[]
    try:
        while not control.done:
            size=len(control.plans)
            control.step()
            if len(control.plans)>size:
                usage.append(resources())
                p=control.plans[-1]
                print(f"  action {len(control.plans)} measured={p['before_mm']:.3f} mm "
                      f"forecast={p['expected_mm']:.3f} mm wall={p['wall_s']:.1f}s",flush=True)
        trace=[dict(time_s=t,x_observed_m=x,y_observed_m=y,yaw_rad=yaw,forward_mm_s=1000*vx,
                    measured_error_mm=distance,phase=phase)
               for t,x,y,yaw,vx,distance,phase in control.trace]
        measured=dict(accepted=control.success,reason=('measured_outside_tolerance'
                 if control.reason=='truth_outside_tolerance' else control.reason),
                 zero_ticks=control.still,stop_mm=control.stop_mm,plus2_mm=control.after_mm,
                 max_mm=control.max_mm,plans=control.plans,control_ticks=len(trace))
        return trace,measured,usage
    finally:
        control.close()

def replay(robot,commands):
    # Commands only. Stored poses and grade metadata are not passed to this function.
    states=[robot.state()]
    warn=False
    for command in commands:
        if not command:
            robot.hold()
        else:
            states.append(robot.step(*command))
            warn=warn or any(robot.d.warning.number)
            if len(states)%1000==0:
                resources()
    return states,warn

def single(robot,form,case,out):
    name=f'{form}_{case}'
    src=PREC/f'ft_{form}_input.json'
    print('START',name,resources(),flush=True)
    start=time.monotonic()
    config=setup(case,form)
    source=PositionSource(config)
    before=robot.state()
    departure=source.collect_before_release(robot)
    home=Home.acquire(departure)
    commands=json.loads(src.read_bytes())['commands']
    history,warnings=replay(robot,commands)
    del commands
    idle=robot.state()
    frames=[]
    port=MeasuredFT(robot,lambda:source.read(robot))
    with record_steps(robot,frames):
        trace,ending,usage=terminal(port,home)
    # Controller has stopped and closed. Only now open the original checkpoints and score.
    recorded=json.loads(src.read_bytes())
    prefix=compare_prefix(recorded,idle,history,warnings)
    physical=assess((before['x'],before['y']),frames,trace,prefix,ending)
    if len(source.fixes)!=100+1+len(trace):
        raise ValueError('unexpected extra sensor call, possibly from a predictor')
    prefixes=[PREC/'fine_return.py',src,precision_env.APP/'locomotion.py',
              precision_env.APP/'plant.py',precision_env.APP/'physics/ft_fit/compare.py']
    sources=prefixes+[HERE/file for file in ('bootstrap.py','sensor.py','local_home.py','truth.py','run.py')]
    actions=[p['pulse'] for p in ending['plans']]
    raw=dict(name=name,form=form,case=case,configuration=asdict(config),home=asdict(home),
             sensor_count=len(source.fixes),prefix=prefix,controller=ending,assessment=physical,
             measured_actions_sha256=hashlib.sha256(json.dumps(actions,sort_keys=True).encode()).hexdigest(),
             model=dict(engine='ft',vin_v=float(robot.vin),mass_kg=float(robot.m.body_mass.sum()),
                        dt_s=float(robot.m.opt.timestep),initial_reference_m=[before['x'],before['y']]),
             cpu=CPU,priority='IDLE_PRIORITY_CLASS',thread_limit=1,python=platform.python_version(),
             mujoco=mj.__version__,onnxruntime=ort.__version__,numpy=np.__version__,
             input_sha256={path.name:digest(path) for path in sources},
             resources_at_plan=usage,resources_at_end=resources(),wall_s=time.monotonic()-start)
    write_csv(out/f'{name}_fixes.csv',[asdict(fix) for fix in source.fixes])
    write_csv(out/f'{name}_control.csv',trace)
    write_csv(out/f'{name}_physics.csv',frames)
    path=out/f'{name}.json'
    path.write_text(json.dumps(raw,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print('END',name,'controller',ending['accepted'],'truth',physical['truth_pass'],
          'peak',physical.get('max_mm'),'wall',round(raw['wall_s'],1),'s',resources(),flush=True)

def batch():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forms',nargs='+',choices=('walk','roll'),default=['walk','roll'])
    parser.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    args=parser.parse_args()
    out=HERE/'runs'
    out.mkdir(exist_ok=True)
    for form in args.forms:
        print('LOAD',form,resources(2610),flush=True)
        robot=make_plant('ft',form)
        try:
            for i,case in enumerate(args.cases):
                if i:
                    robot.reset()  # Ordinary new-trial STAND only, no saved state injection.
                single(robot,form,case,out)
                gc.collect()
        finally:
            robot.close()
            del robot
            gc.collect()

if __name__=='__main__':
    batch()


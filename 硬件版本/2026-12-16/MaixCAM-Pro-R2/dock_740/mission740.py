"""Private, single-CPU, 7.40 V FT pilot. Never uses a 6 V command recording."""
import sys
sys.dont_write_bytecode=True
from setup740 import HERE,ANCHOR,LOCAL,APP,PREC,VIN,configure,memory
CPU=configure() if __name__=='__main__' else None
import argparse, csv, gc, hashlib, importlib.util, json, math, time
from dataclasses import asdict
from pathlib import Path
import duck_env
import cv2
cv2.setNumThreads(1)
import numpy as np
import onnxruntime as ort
import mujoco as mj
import locomotion, plant, mapping
from pc_brain import Brain
from brain.smol_vlm import ASSETS,WEIGHTS
from local_home import Home,MeasuredFT
from instrument import Instrument,condition
from truth import assess,record_steps
from experiment import terminal
from run import write_csv

OUT=HERE/'runs'
def require(v,msg):
    if not v:
        raise ValueError(msg)

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def save(path,data):
    path.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2),encoding='utf8')

def verify_plant(robot):
    spec=json.loads(locomotion.HD.read_bytes())
    torque=VIN*spec['kt']/spec['R']
    require(robot.vin==VIN and robot.m.nu==14 and robot.m.opt.timestep==.005,'wrong voltage or model')
    require(np.allclose(robot.m.actuator_forcerange[:,1],torque,rtol=0,atol=1e-8) and
            np.allclose(robot.m.actuator_forcerange[:,0],-torque,rtol=0,atol=1e-8),'torque limit')
    return dict(vin_v=robot.vin,engine='ft',form=robot.form,torque_limit_nm=torque,
                dt_s=float(robot.m.opt.timestep),mass_kg=float(robot.m.body_mass.sum()),
                nq=robot.m.nq,nu=robot.m.nu,reference_xy_m=robot.d.qpos[:2].tolist())

def new_plant(form):
    b=plant._ft_factory()(form,vin=VIN)
    verify_plant(b)
    return b

class LogPort:
    def __init__(self,robot):
        self.robot=robot
        self.commands=[]
    def __getattr__(self,k):
        return getattr(self.robot,k)
    def hold(self):
        self.commands.append([])
        self.robot.hold()
    def step(self,*args):
        self.commands.append(list(args))
        return self.robot.step(*args)

class NavigationLog:
    def __init__(self,mapper,robot):
        self.mapper=mapper
        self.robot=robot
        self.events=[]
    def __getattr__(self,k):
        return getattr(self.mapper,k)
    def plan(self,*args,**kwargs):
        output=self.mapper.plan(*args,**kwargs)
        goal=kwargs['goal']
        self.events.append(dict(time_s=self.robot.state()['t'],goal_x_m=goal[0],goal_y_m=goal[1],
             vx=output['vx'],wz=output['wz'],reason=output['reason']))
        return output

def new_pilot(form):
    # Private module, same original Pilot logic. Only the voltage-capable factory is injected.
    spec=importlib.util.spec_from_file_location('_voltage_pilot',APP/'pilot.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def make(engine,mode):
        require(engine=='ft' and mode==form,'unexpected simulator')
        return new_plant(mode)
    module.make_plant=make
    controller=module.Pilot('ft',form)
    require(controller.availability['rua']['fusion_available'],'local SmolVLM + mini_vla assets unavailable')
    original=ort.InferenceSession
    def single(path,options,**kwargs):
        options.intra_op_num_threads=options.inter_op_num_threads=1
        return original(path,options,**kwargs)
    # Load actual offline weights ahead of motion. No changes to model or outputs.
    ort.InferenceSession=single
    try:
        controller.brain.warmup()
    finally:
        ort.InferenceSession=original
    controller.robot=LogPort(controller.robot)
    controller.mapper=NavigationLog(controller.mapper,controller.robot)
    return controller

def states(s,phase):
    return dict(phase=phase,time_s=s['t'],x_m=s['x'],y_m=s['y'],yaw_rad=s['yaw'],forward_m_s=s['vx'],
                height_m=s['height'],fallen=int(s['fallen']),virtual_contact=int(s['contact']))

def pilot_run(form,instrument):
    p=new_pilot(form)
    robot=p.robot.robot
    model=verify_plant(robot)
    home=Home.acquire(instrument.calibration(robot))
    seq=0
    keeps=0
    stages=[]
    rows=[states(robot.state(),'STAND')]
    decisions=[]
    def command(op,**kwargs):
        nonlocal seq,keeps
        seq+=1
        keeps+=int(op=='keep')
        p.command(dict(op=op,stamp=time.monotonic(),epoch=p.epoch,client='isolated_ft_740',seq=seq,**kwargs))
    start=time.monotonic()
    try:
        print('WARMED',form,memory(),flush=True)
        command('voice',text='执行综合任务')
        next_keep=start+.2
        warning=False
        for _ in range(11000):
            if p.paused:
                break
            if time.monotonic()>=next_keep:
                command('keep')
                next_keep=time.monotonic()+.2
            if p.pending:
                try:
                    p.pending[2].result(.025)
                except TimeoutError:
                    pass
            tick=p.steps
            live=p.pending
            p.tick()
            s=robot.state()
            warning=warning or any(robot.d.warning.number)
            phase=p.tour.phase if p.tour else 'idle'
            if p.steps>tick:
                rows.append(states(s,phase))
            if live is not None and p.pending is not live:
                decisions.append(dict(time_s=s['t'],backend=p.backend,elapsed_ms=p.inference_ms,reason=p.reason))
            if not stages or stages[-1]['phase']!=phase:
                stages.append(states(s,phase))
                print(form,phase,round(s['t'],3),p.reason,flush=True)
            if p.ticks%500==0 and memory()['available_mb']<1600:
                p.stop('资源保护停止')
        if not p.paused:
            p.stop('试验时长超限')
        nav=p.mapper.events
        phases=[r['phase'] for r in stages]
        expected=['lap','pivot','approach','inspect','return','settle','idle']
        ok=bool(p.laps==1 and p.reason.startswith('综合任务完成') and phases==expected and
                    len(nav)>0 and nav[-1]['reason']=='已到达' and not warning and
                    not any(s['fallen'] or s['virtual_contact'] for s in rows))
        mission=dict(prefix_valid=ok,form=form,command='执行综合任务',stages=stages,
               mode='live Pilot, no input replay',laps=p.laps,reason=p.reason,
               steps=p.steps,holds=sum(not c for c in p.robot.commands),heartbeats=keeps,
               planner_calls=len(nav),inferences=len(decisions),backend=p.backend,model=model,
               wall_s=time.monotonic()-start,warning=warning,resources=memory())
        save(OUT/f'{form}_mission.json',mission)
        save(OUT/f'{form}_commands.json',dict(vin_v=VIN,form=form,commands=p.robot.commands))
        write_csv(OUT/f'{form}_mission.csv',rows)
        write_csv(OUT/f'{form}_navigation.csv',nav)
        write_csv(OUT/f'{form}_inference.csv',decisions)
        return robot,home,mission
    finally:
        p.close()

def single(form):
    print('INIT',form,memory(),flush=True)
    cfg=condition(form,'tracked')
    instrument=Instrument(cfg)
    start=time.monotonic()
    b,home,prefix=pilot_run(form,instrument)
    gc.collect()
    try:
        print('HANDOVER',form,prefix['prefix_valid'],memory(),flush=True)
        params=dict(key=form,configuration=asdict(cfg),home=asdict(home),prefix=prefix,
                    model=prefix['model'],cpu=CPU,priority='IDLE_PRIORITY_CLASS',thread_limit=1,
                    mujoco=mj.__version__,onnxruntime=ort.__version__,numpy=np.__version__,
                    opencv=cv2.__version__)
        if prefix['prefix_valid']:
            instrument.begin_terminal(b.state()['t'])
            port=MeasuredFT(b,lambda:instrument.read(b))
            frames=[]
            with record_steps(b,frames):
                trace,ending=terminal(port,home)
            result=assess(tuple(prefix['model']['reference_xy_m']),frames,trace,prefix,ending)
            params.update(controller=ending,assessment=result,occlusion_start_s=None,samples=len(instrument.measurements))
            for label,rows in [('anchor',instrument.packets),('fixes',instrument.measurements),
                               ('control',trace),('physics',frames)]:
                write_csv(OUT/f'{form}_{label}.csv',rows)
        inputs=[Path(__file__),HERE/'setup740.py',APP/'physics/ft_fit/compare.py',APP/'physics/ft_fit/geometry.json',
                locomotion.HD,locomotion.POLICIES[form],APP/'brain/mini_vla.npz',APP/'brain/smol_vlm.py']
        if form=='walk':
            inputs.append(locomotion.POLICIES['pose'])
        inputs.extend(WEIGHTS/k for k in ASSETS)
        inputs.extend(APP/(k+'.py') for k in ('locomotion','pilot','plant','senses','arena','pc_brain','mapping','itinerary','mini_vla'))
        inputs.extend(LOCAL/k for k in ('bootstrap.py','local_home.py','sensor.py','truth.py','run.py'))
        inputs.extend(ANCHOR/k for k in ('paths.py','anchor.py','instrument.py','experiment.py'))
        inputs.extend([PREC/'fine_return.py',OUT/f'{form}_commands.json'])
        params.update(input_sha256={str(path):digest(path) for path in inputs},
                      wall_s=time.monotonic()-start,resources=memory())
        save(OUT/f'{form}.json',params)
        print('END',form,prefix['reason'],params.get('assessment',{}).get('max_mm'),
              params.get('controller',{}).get('reason'),memory(),flush=True)
    finally:
        b.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('form',choices=['walk','roll'])
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for i in range(3):
        require(memory()['available_mb']>=2410,'pressure on host RAM, retry later')
        if i<2:
            time.sleep(1.)
    single(args.form)

if __name__=='__main__':
    main()


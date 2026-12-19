"""Resample only the terminal localization. Replay this experiment's live 7.40 V Pilot prefix."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import compensate as bench
from setup740 import configure, memory
CPU=configure() if __name__=='__main__' else None
from mission740 import digest, save, require, write_csv
from truth import record_steps,assess
from experiment import terminal
from local_home import Home,MeasuredFT
from instrument import Instrument,condition
from audit740 import read,replay_to_handover
from dataclasses import replace,asdict
import gc,json,math,argparse,time

SEEDS={
    ('walk','noiseA'):(73211,95411),('roll','noiseA'):(73213,95413),
    ('walk','noiseB'):(73217,95417),('roll','noiseB'):(73219,95419)
}

def one(b,form,label):
    start=time.monotonic()
    src=bench.HERE/'runs'/'ratio'/'first'
    dst=bench.HERE/'runs'/'ratio'/label
    dst.mkdir(parents=True,exist_ok=True)
    base=json.loads((src/(form+'.json')).read_bytes())
    for field in ('input_sha256','compensation_input_sha256'):
        require(all(digest(Path(p))==h for p,h in base[field].items()),'changed reference')
    require(bench.model_report(b)==base['model'],'changed motor setting')
    require(base['prefix']['prefix_valid'],'incomplete mission')
    body,anchor=SEEDS[(form,label)]
    cfg=replace(condition(form,'tracked'),body_seed=body,anchor_seed=anchor)
    sensor=Instrument(cfg)
    home=Home.acquire(sensor.calibration(b))
    rows=read(src/(form+'_mission.csv'))
    mismatch=replay_to_handover(b,src,form,rows)
    sensor.begin_terminal(b.state()['t'])
    port=MeasuredFT(b,lambda:sensor.read(b))
    frames=[]
    with record_steps(b,frames):
        trace,ending=terminal(port,home)
    result=assess(base['model']['reference_xy_m'],frames,trace,base['prefix'],ending)
    item=dict(key=form,configuration=asdict(cfg),home=asdict(home),prefix=base['prefix'],
          model=base['model'],cpu=CPU,priority='IDLE_PRIORITY_CLASS',thread_limit=1,
          controller=ending,assessment=result,occlusion_start_s=None,samples=len(sensor.measurements),
          trial=label,mode='ratio',prefix_max_abs_diff=mismatch,wall_s=time.monotonic()-start,
          live_pilot=False,original_740_input_sha256=digest(src/(form+'_commands.json')),
          replay_source_sha256=digest(Path(__file__)))
    for key,data in [('anchor',sensor.packets),('fixes',sensor.measurements),('control',trace),('physics',frames)]:
        write_csv(dst/f'{form}_{key}.csv',data)
    save(dst/(form+'.json'),item)
    print('END',form,label,'pulse count',len(ending['plans']),'controller',ending['reason'],
          '5ms peak',result.get('max_mm'),'n',result.get('window_samples'),'wall',round(item['wall_s'],1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('form',choices=['walk','roll'])
    p.add_argument('--labels',nargs='+',default=['noiseA','noiseB'],choices=['noiseA','noiseB'])
    args=p.parse_args()
    require(memory()['available_mb']>2260,'host memory pressure')
    robot=bench.prepare(args.form,'ratio')
    try:
        for i,label in enumerate(args.labels):
            if i:
                robot.reset()
            output=bench.HERE/'runs'/'ratio'/label/(args.form+'.json')
            if output.exists():
                raise FileExistsError('preserve earlier run: '+str(output))
            print('START',args.form,label,SEEDS[args.form,label],memory(),flush=True)
            one(robot,args.form,label)
            gc.collect()
    finally:
        robot.close()


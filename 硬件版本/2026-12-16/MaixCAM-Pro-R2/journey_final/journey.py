"""Offline coordinator for the same 7.40 V FT body, without changing the application.
First task: 75 Hz measured precision lap (its own 650 s limit).  The normal
85 s Tour.lap is NOT performed or claimed.  At rest, jump to the existing
inspection task's pivot state, retain map and rigid-body state, enable separate
servo P gain for the 50 Hz RL mode, then do mission + original BFS + fine return.
The original mapper and navigation still use simulation pose. No hardware.
"""
from pathlib import Path
import os,sys,json,time,math,gc,hashlib,traceback
from dataclasses import asdict,replace
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'supply_trial'))
import volts as v
v.init()
import duck_env,precision_lap,queue_bridge as q,visual_run as vr,plant,locomotion
import numpy as np
sys.path.insert(0,str(ROOT/'dock_740'))
import mission740 as m
import instrument as anchor
from itinerary import Tour,PHASES
from local_home import Home,MeasuredFT
from truth import assess,record_steps
from experiment import terminal
from pymath_journey import check_sample
assert Path(precision_lap.__file__).resolve().parent==v.HOME and Path(m.__file__).resolve().parent==ROOT/'dock_740'
precision_lap.BENCH_VIN=7.4
q.cv2.setNumThreads(1)
VIN=7.4
seeds=[302083,844903]
FROZEN=HERE/'sealed.json'
choices={'ratio':30./VIN,'kp4':4.}
def js(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def studies():
 wk=ROOT/'supply_trial'/'frozen-walk.json';rk=ROOT/'supply_roll'/'sealed.json'
 assert sha(wk)=='b7f29e9a7ee1ea4f3fed38ba9e508b10047b68ce377767c65220daec2cf2788e'and sha(rk)=='c46ad096a9881f25fe7de997246201e7d1c5360a15da72e153db72b7efc0f016'
 return {'walk':js(wk)['case']['settings'],'roll':js(rk)['settings']}
def assets():
 s=[Path(__file__),HERE/'pymath_journey.py',v.HOME/'protocol.json',ROOT/'supply_trial'/'frozen-walk.json',ROOT/'supply_roll'/'sealed.json',locomotion.HD,locomotion.ROLLER_XML,
    locomotion.TRAIN/'scene_maixcam.xml',locomotion.TRAIN/'assembly_model.py',*locomotion.POLICIES.values(),
    *(m.APP/k for k in ('pilot.py','itinerary.py','arena.py','plant.py','senses.py','speech.py','mapping.py','pc_brain.py','brain/mini_vla.npz','brain/smol_vlm.py')),
    *(m.WEIGHTS/k for k in m.ASSETS),
    *(ROOT/f for f in ('dock_740/mission740.py','dock_740/setup740.py','dock_anchor/instrument.py','dock_anchor/anchor.py','dock_anchor/experiment.py','dock_local/truth.py','dock_local/local_home.py','actuation/bench_act.py'))]
 assert v.environment()==js(v.HOME/'protocol.json')['setup']
 return {str(p):sha(p)for p in s}
def sealed(mode):
 return dict(gaits=studies(),seeds=seeds,vin=VIN,mode=mode,kp=choices[mode],files=assets(),
            survey='10Hz synthetic ToF + simulator pose; 20 Hz known stationary external anchor at end',requirements=
            '5 ms full track peak, first crossing radius through end of lap, final 4s after BFS, all <=5 mm; nonzero BFS; unchanged state; no retries',
            timing='standalone lap <=650s, then original Tour pivot to goal, original Tour 85s lap not executed')
class Guards:
 def __init__(self,p):
  self.p=p;self.seq=0;self.nkeep=0;self.start=time.monotonic();self.lastkeep=self.start
 def send(self,op,**kw):
  self.seq+=1;t=time.monotonic()
  self.p.command(dict(op=op,client='ft_offline_journey',stamp=t,epoch=self.p.epoch,seq=self.seq,**kw))
  self.nkeep+=int(op=='keep');self.lastkeep=t
 def tick(self):
  if time.monotonic()-self.lastkeep>.24:self.send('keep')
  self.p.tick()
def pose_digest(bot):
 xy=np.r_[bot.d.time,bot.d.qpos,bot.d.qvel]
 return hashlib.sha256(xy.tobytes()).hexdigest()
def finish_tour(out,p,g,bot,origin,gain,seq):
 assert p.tour is None and p.mode=='line'and p.laps==1 and not p.fault
 s=bot.state();gain0=bot.bam.model.actuator.kp
 assert gain0==5. and abs(s['vx'])<.005
 d0=pose_digest(bot)
 bot.bam.model.actuator.kp=gain
 p.tour=Tour(origin,since=s['t'])
 p.tour.change(p,'pivot')
 d1=pose_digest(bot)
 assert d1==d0 and bot.vin==7.4 and id(p.robot.robot)==id(bot)
 stages=[m.states(s,'pivot')];decisions=[];motion=[]
 print('BOUNDARY',seq,round(s['t'],3),s['x'],s['y'],p.frame,gain,m.memory()['available_mb'],flush=True)
 with record_steps(bot,motion):
  for _ in range(8500):
   if p.paused:break
   if p.pending:
    try:p.pending[2].result(.025)
    except TimeoutError:pass
   old=p.pending
   g.tick()
   state=bot.state()
   if old is not None and p.pending is not old:
    decisions.append(dict(t=state['t'],backend=p.backend,ms=p.inference_ms,reason=p.reason))
   phase=p.tour.phase if p.tour else 'idle'
   if phase!=stages[-1]['phase']:
    stages.append(m.states(state,phase))
    print('NEXT',phase,round(state['t'],3),p.reason,flush=True)
  if not p.paused:p.stop('巡检未在离线试验时长内完成')
 nav=p.mapper.events
 safe=not any(r['fallen'] or r['warning'] or r['virtual_contact']for r in motion)
 ok=bool(safe and p.reason.startswith('综合任务完成')and [s['phase']for s in stages]==['pivot','approach','inspect','return','settle','idle']and
    len(nav)>0 and nav[-1]['reason']=='已到达'and len(decisions)>0)
 report=dict(prefix_valid=ok,stages=stages,reason=p.reason,planner_calls=len(nav),vlm_calls=len(decisions),camera_frames=p.frame,step_count=p.steps,transition_hashes=[d0,d1],
      kp_line=gain0,kp_tour=gain,pre_dock_radius_mm=math.hypot(bot.d.qpos[0],bot.d.qpos[1])*1000,safe=safe,heartbeats=g.nkeep)
 m.write_csv(out/'inspect_5ms.csv',motion)
 if nav:m.write_csv(out/'bfs.csv',nav)
 if decisions:m.write_csv(out/'inference.csv',decisions)
 v.write(out/'post_commands.json',dict(commands=p.robot.commands))
 v.write(out/'inspection.json',report)
 return report

def lap(out,p,g,bot,form,seed,mode,origin):
 cmd=v.plan[form];q.PLANS[cmd]=replace(q.PLANS[cmd],**studies()[form]);q.HERE=vr.HERE=out
 g.send('voice',text='开始巡线')
 assert p.mode=='line'and p.tour is None and bot.d.time==0.
 base=q.QueuedVision;make=plant.make_plant
 port=p.robot
 old_step=port.step;old_vision=p._vision;report={}
 def make_ft(engine,model):
  assert engine=='ft'and model==form and bot.d.time==0.
  return bot
 class Lap(base):
  def __init__(self,*args,**kwargs):
   super().__init__(*args,**kwargs)
   self.active=False
   def sense_only(now):
    # Preserve the original map, range and heartbeat guards. One-way: range
    # interlock and map never transmit position or heading to the lane policy.
    p._sense(now)
    p.v=.030
    p.w=0.
    p.reason='独立测量巡线'
   def advance(*args):
    assert p.mode=='line'and not self.active
    self.active=True
    state=base.step(self)
    self.active=False
    return state
   p._vision=sense_only;port.step=advance
  def step(self):
   g.tick()
   if p.paused and not self.done:
    self.done=True;self.reason='guard_'+p.reason
   if self.done:
    p._vision=old_vision;port.step=old_step
    if not p.paused and self.complete and self.control.brake_time is not None:
     # Scheduler advances on task completion, never on the measured error.
     status=finish_tour(out,p,g,bot,origin,choices[mode],seed)
     report.update(status)
    else:report.update(prefix_valid=False,reason=p.reason,planner_calls=0)
   return bot.state()
 try:
  q.QueuedVision=Lap;plant.make_plant=make_ft
  result=q.exercise(form,cmd,'mix6',seed,'fusion_jpeg')
 finally:
  p._vision=old_vision;port.step=old_step
  q.QueuedVision=base;plant.make_plant=make
 return result,report
def run(form,seed,mode,label):
 lock=None
 if label=='held':
  lock=sha(FROZEN)
  assert seed in seeds and js(FROZEN)['study']==sealed(mode)
 else:assert seed not in seeds
 out=HERE/label/mode/f'{form}_{seed}';out.mkdir(parents=True,exist_ok=False)
 cfg=replace(anchor.condition(form,'tracked'),body_seed=seed+1000001,anchor_seed=seed+2000003)
 v.write(out/'start.json',dict(form=form,seed=seed,mode=mode,datetime=v.stamp(),label=label,lock=lock,sensor=asdict(cfg)))
 try:
  start=time.perf_counter();p=m.new_pilot(form);bot=p.robot.robot
  assert bot.bam.model.actuator.kp==5. and bot.vin==VIN
  info=m.verify_plant(bot)
  instrument=anchor.Instrument(cfg)
  home=Home.acquire(instrument.calibration(bot));origin=(0.,0.)
  g=Guards(p)
  try:line,prefix=lap(out,p,g,bot,form,seed,mode,origin)
  finally:p.close()
  del p,g;gc.collect()
  prefix_ok=prefix['prefix_valid']
  obj=dict(form=form,seed=seed,mode=mode,config=asdict(cfg),home=asdict(home),model=info,prefix=prefix,
    line_ok=line['transport']['passed'],line_peak_mm=line['max_mm'],finish_peak_mm=line['transport'].get('peak_radius_5ms_mm'),
    lap_time_s=line['lap_seconds'],lap_end_s=line['seconds'],joint_pass=False,hardware_accepted=False)
  if prefix_ok:
   d2=pose_digest(bot)
   instrument.begin_terminal(bot.state()['t']);port=MeasuredFT(bot,lambda:instrument.read(bot))
   frames=[]
   with record_steps(bot,frames):
    d3=pose_digest(bot)
    trace,ending=terminal(port,home)
   assert d2==d3
   evaluation=assess(origin,frames,trace,prefix,ending)
   for k,rows in [('anchor',instrument.packets),('fixes',instrument.measurements),('control',trace),('physics',frames)]:
    m.write_csv(out/(k+'.csv'),rows)
   ok=bool(evaluation['demonstrated']and evaluation['max_speed_mm_s']<5.)
   obj.update(dock_transition_hashes=[d2,d3],controller=ending,assessment=evaluation,dock_ok=ok,
       joint_pass=bool(ok and obj['line_ok']and prefix_ok))
  obj.update(wall_s=time.perf_counter()-start,resources=m.memory())
  v.write(out/'summary.json',obj)
  check_sample(out)
  print('COMPLETE',label,form,seed,mode,obj['joint_pass'],obj['line_peak_mm'],obj.get('assessment',{}).get('max_mm'),flush=True)
 except Exception:
  (out/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
  raise
if __name__=='__main__':
 if sys.argv[1]=='freeze':
  v.write(FROZEN,dict(at=v.stamp(),study=sealed(sys.argv[2])))
  print(sha(FROZEN))
 elif sys.argv[1]=='held':
  active=js(FROZEN)['study'];assert active==sealed(active['mode'])
  for seed in seeds:
   for form in ['walk','roll']:run(form,seed,active['mode'],'held')
 elif sys.argv[1]=='dev':run(sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5]if len(sys.argv)>5 else 'dev')
 elif sys.argv[1]=='check':print('SOURCES',len(assets()),'TOUR',PHASES,'MEM',m.memory())
 else:raise ValueError(sys.argv[1])


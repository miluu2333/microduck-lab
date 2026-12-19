"""Replay old lap and inspection commands, verify state digests at both boundaries.
The original result remains in place. This script only performs an isolated regression."""
from pathlib import Path
import sys,json,time,os
D=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(D/'journey_review'))
import split_core as sc
from split_core import j
import mujoco as mj,numpy as np
from dataclasses import replace,asdict
def replay(key,which,tag):
 src=(D/which/('dev'if key.endswith('_914')else'held')/'ratio'/key)
 ref=j.js(src/'summary.json');form=ref['form'];seed=ref['seed']
 path=D/'replay'/tag/which/key
 path.mkdir(exist_ok=False,parents=True)
 model=j.m.new_plant(form)
 if which in ('journey_split','journey_final','journey_review'):
  sc.physical=model.bam
  model.bam.vin_drop_resistance=None
  model.bam.__class__=sc.ThreeSources
 cfg=replace(j.anchor.condition(form,'tracked'),body_seed=seed+1000001,anchor_seed=seed+2000003)
 sensor=j.anchor.Instrument(cfg)
 home=j.Home.acquire(sensor.calibration(model))
 assert asdict(home)==ref['home']
 initial_file,=src.glob('queue_*.npz')
 with np.load(initial_file)as z:
  act=z['target_rad'];truth=z['trace']
 for k,target in enumerate(act):
  model.bam.q_target[:]=target
  model.bam.update();mj.mj_step(model.m,model.d)
  if k%4==3:mj.mj_forward(model.m,model.d)
  if k%200==199:assert np.max(abs(model.d.qpos[:3]-truth[k+1,1:4]))<1e-10
 print('AFTER LAP',j.pose_digest(model),len(act),flush=True)
 assert j.pose_digest(model)==ref['prefix']['transition_hashes'][0]
 model.bam.model.actuator.kp=j.choices['ratio']
 replay_cmd=j.js(src/'post_commands.json')['commands']
 for cmd in replay_cmd:
  if cmd:model.step(*cmd)
  else:model.hold()
 print('AFTER INSPECTION',j.pose_digest(model),len(replay_cmd),flush=True)
 assert j.pose_digest(model)==ref['dock_transition_hashes'][0]
 sensor.begin_terminal(model.state()['t'])
 box=j.MeasuredFT(model,lambda:sensor.read(model))
 frames=[]
 with j.record_steps(model,frames):
  trace,ending=j.terminal(box,home)
 result=j.assess((0.,0.),frames,trace,ref['prefix'],ending)
 for k,rows in [('anchor',sensor.packets),('fixes',sensor.measurements),('control',trace),('physics',frames)]:
  j.m.write_csv(path/(k+'.csv'),rows)
 accepted=bool(result['demonstrated']and result['max_speed_mm_s']<5)
 comp=dict(model=which,tag=tag,controller=ending,assessment=result,source=str(src.relative_to(D)),controller_sha256=j.sha(Path(sc.__file__)),walker_sha256=j.sha(Path(sc.walk_plan.__file__)),planner_sha256=j.sha(Path(sc.roll_plan.__file__)),
       passed=accepted,hardware_accepted=False,current_max_mm=result.get('max_mm'),end_mm=frames[-1]['err_mm'],
       old_ok=ref['joint_pass'],old_max_mm=ref['assessment'].get('max_mm'),old_end_mm=float((src/'physics.csv').read_text(encoding='utf-8-sig').splitlines()[-1].split(',')[14]),
       old_max_speed_mm_s=ref['assessment'].get('max_speed_mm_s'),old_reason=ref['controller']['reason'],same_boundaries=True,commands=len(act)+len(replay_cmd),
       original_summary_sha256=j.sha(src/'summary.json'),old_lap_sha256=j.sha(initial_file),old_rl_sha256=j.sha(src/'post_commands.json'))
 j.v.write(path/'comparison.json',comp)
 print('SUMMARY',key,accepted,ending['reason'],comp['end_mm'],result.get('max_mm'),result.get('max_speed_mm_s'),flush=True)
 model.close()
if __name__=='__main__':replay(*sys.argv[1:])


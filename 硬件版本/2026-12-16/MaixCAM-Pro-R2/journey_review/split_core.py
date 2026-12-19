"""Isolated simulation. Three feeder impedances and a motion gate before the 4 s test.
No changes on disk to the application, the EDA project, or earlier experiments."""
import sys,json,time,math,hashlib
from pathlib import Path
import journey as j
import experiment,roll_plan,walk_plan
import fine_return as fine
from local_home import LocalDock
import numpy as np
from bam.mujoco import MujocoController
HERE=Path(__file__).resolve().parent
assert j.HERE==HERE and HERE.name=='journey_review'
v=j.v
CONFIG=j.ROOT/'supply_branch'/'frozen.json'
profile=j.js(CONFIG)['study']['parameters']['split']
assert profile==dict(group=.020,leaf=.050,idle=.020,shared=False,rail=[7.4]*3)
G=np.array([0]*5+[2]*4+[1]*5)
M=np.eye(3,dtype=int)[G].T
assert G.tolist()==j.js(CONFIG)['study']['groups']
base_new=j.m.new_pilot
base_assets=j.assets
base_write=v.write
physical=None
data=[]
copy_steps=0
# These parameters are fixed before the first test. The check is causal.
hold=dict(sample_hz=50,minimum_ticks=50,maximum_ticks=130,forward_last_ticks=20,abs_forward_limit_mm_s=2.,
          drift_limit_mm=.55,average_ticks=13,final_radius_mm=3.4,observe_radius_mm=4.4)
class ThreeSources(MujocoController):
 def update(self):
  global copy_steps
  d=self.mujoco_data
  a=self.model.actuator
  duty=getattr(a,'duty_cycle',None)
  pwm=duty if duty is not None else np.zeros(14)
  torque=d.qfrc_actuator[self.dof_indexes]
  prev=(pwm*torque)/self.model.kt.value
  current=prev+profile['idle']
  group_current=M@current
  voltage=np.maximum(5.4,(np.asarray(profile['rail'])-profile['group']*np.maximum(group_current,0.))[G]-profile['leaf']*np.maximum(current,0.))
  real=self is physical
  assert real==(d is physical.mujoco_data) and real==(self.mujoco_model is physical.mujoco_model)
  if real:
   assert abs(d.time-.005*len(data))<1e-6
   data.append(np.concatenate(([d.time,a.kp],prev,voltage)))
  else:copy_steps+=1
  old=a.vin
  a.vin=voltage
  try:
   super().update()
   if np.max(abs(self.control-voltage*a.duty_cycle))>2e-15:raise ValueError('voltage mismatch')
  finally:a.vin=old
def pilot(form):
 global physical
 p=base_new(form);bot=p.robot.robot;b=bot.bam
 assert physical is None and type(b)==MujocoController
 assert b.vin_drop_resistance==.1 and b.vin_min==5.4
 assert np.array_equal(b.act_indexes,np.arange(14))
 assert bot.names[5].startswith('neck') and bot.names[9].startswith('right')
 assert b.model.actuator.vin==7.4 and b.model.actuator.max_current is None
 physical=b
 b.vin_drop_resistance=None
 b.__class__=ThreeSources
 return p
class QuietDock(LocalDock):
 def __init__(self,*args,**kw):
  super().__init__(*args,**kw)
  self.wait=0;self.cool=False
 def _plan(self,s):
  self.cool=False
  r=1000*fine.distance(s,self.origin)
  if self.wait==0 and r>=hold['final_radius_mm']:
   return super()._plan(s)
  if self.wait and r>hold['observe_radius_mm']:
   self.wait=0
   return super()._plan(s)
  n=hold['minimum_ticks']
  if self.wait>=n:
   tail=self.trace[-n:];k=hold['average_ticks']
   assert len(tail)==n and all(pt[-1]=='precheck'for pt in tail)
   xy=np.array([pt[1:3]for pt in tail])*1000
   dv=np.linalg.norm(np.mean(xy[-k:],axis=0)-np.mean(xy[:k],axis=0))
   vmax=1000*max(abs(pt[4])for pt in tail[-hold['forward_last_ticks']:])
   keep=r<hold['final_radius_mm'] and vmax<hold['abs_forward_limit_mm_s'] and dv<=hold['drift_limit_mm'] and max(pt[5]for pt in tail)<=hold['observe_radius_mm']
   if keep:
    self.wait=0
    return super()._plan(s)
   if self.wait>=hold['maximum_ticks']:
    self.stop('quiet_window_timeout')
    return
  self.pulse=fine.Pulse(n=0,rest=1)
  self.remaining=1
  self.cool=True
  self.wait+=1
 def step(self):
  k=len(self.trace)
  state=super().step()
  if self.cool and not self.done and len(self.trace)>k:
   self.trace[-1]=(*self.trace[-1][:-1],'precheck')
   self.cool=False
  return state
def save(p,value):
 if p.name=='summary.json':
  a=np.asarray(data);assert np.isfinite(a).all()and len(a)>0
  n=round(value['lap_end_s']/.005)
  assert np.all(a[:n,1]==5.) and np.all(a[n:,1]==30./7.40)
  f=p.parent/'feed.npz'
  np.savez_compressed(f,time_s=a[:,0],kp=a[:,1],previous_A=a[:,2:16],voltage=a[:,16:])
  cur=(a[:,2:16]+profile['idle'])@M.T
  extra=dict(profile=profile,hold=hold,feed_sha256=j.sha(f),forecast_steps=copy_steps,real_steps=len(data),peak_A=cur.max(0).tolist(),
     minimum_A=cur.min(0).tolist(),branch_min_V=[float(np.min(a[:,16:][:,G==g]))for g in (0,1,2)])
  if value['seed']==914:
   target=j.ROOT/'supply_branch'/'pilot'/'split'/'740'
   path,=p.parent.glob('queue_*.npz')
   with np.load(path)as aa,np.load(target/path.name)as bb:
    extra['reproduced']={k:bool(np.array_equal(aa[k],bb[k]))for k in ('trace','input_frame','target_rad','frame_step','rgb')}
    assert all(extra['reproduced'].values()),extra['reproduced']
  value['split']=extra
 return base_write(p,value)
def files():
 m=base_assets()
 for p in [Path(__file__).resolve(),CONFIG,HERE/'walk_plan.py',HERE/'roll_plan.py',HERE/'split_campaign.py',j.ROOT/'dock_local'/'sensor.py',j.ROOT/'precision'/'fine_return.py',j.ROOT/'dock_local'/'bootstrap.py',j.ROOT/'dock_anchor'/'paths.py']:
  m[str(p)]=j.sha(p)
 return m
j.assets=files
j.m.new_pilot=pilot
experiment.LocalDock=QuietDock
v.write=save


"""Offline FT branch sensitivity experiment, never import hardware transport.

Replay the exact original shared-rail case first. Simulated drop is causally based
on the previous plant sample. This is neither a DC/DC model nor a current rating.
"""
import volts as v
from dataclasses import asdict,replace
import json,sys,math,inspect
from pathlib import Path
v.init()
import duck_env,precision_lap,queue_bridge as q,plant,locomotion,bench_act
import numpy as np,bam.mujoco,bam.feetech.actuator,bam.actuator
q.cv2.setNumThreads(1)
H=v.HOME;R=H.parent
# Independent regulated voltage sources, nominal hand-wire and elevated resistance.
# Group order is left leg, right leg, head. Resistances are loop values in ohms.
profiles={
 'reference':dict(rail=[7.4]*3,group=.100,leaf=0.,idle=0.,shared=True),
 'split':dict(rail=[7.4]*3,group=.020,leaf=.050,idle=.020,shared=False),
 'loss':dict(rail=[7.4]*3,group=.050,leaf=.100,idle=.020,shared=False),
 'leftlow':dict(rail=[7.35,7.45,7.4],group=.020,leaf=.050,idle=.020,shared=False),
 'rightlow':dict(rail=[7.45,7.35,7.4],group=.020,leaf=.050,idle=.020,shared=False)}
groups=np.array([0]*5+[2]*4+[1]*5)
mapping=np.eye(3,dtype=int)[groups].T
plan={'walk':R/'supply_trial'/'frozen-walk.json','roll':R/'supply_roll'/'sealed.json'}
stages={'pilot':[(case,f,914)for case in profiles for f in ('walk','roll')],
        'replicate':[('split',f,s)for s in (604213,312523,791363,835237)for f in ('walk','roll')]}
def js(p):return json.loads(p.read_text(encoding='utf8'))
def loadplan(form):
 cfg=js(plan[form]);return cfg.get('case',cfg)['settings']
def record():
 primary=[H/'protocol.json',Path(__file__),*plan.values(),bench_act.CAL,locomotion.HD,locomotion.ROLLER_XML,
           locomotion.TRAIN/'scene_maixcam.xml',locomotion.TRAIN/'assembly_model.py',v.APP/'plant.py',v.APP/'physics/ft_fit/compare.py',
           R/'actuation'/'bench_act.py',*(Path(x.__file__) for x in [bam.mujoco,bam.actuator,bam.feetech.actuator])]
 assert v.environment()==js(H/'protocol.json')['setup']
 return json.loads(json.dumps(dict(groups=groups.tolist(),order=['left','right','head'],parameters=profiles,program=stages,
    gait={f:loadplan(f)for f in plan},source_sha256={str(i):v.sha(i) for i in primary},
    rule='Pass iff original directed lap, all 5 ms abs. lateral <=5 mm and home from crossing <=5 mm, last4 speed <5 mm/s, no fall. All conditions kept.')))
def readseal():
 r=js(H/'frozen.json')
 assert r['study']==record()
 return r['study']
def lock():
 assert not (H/'pilot').exists()
 v.write(H/'frozen.json',dict(frozen=v.stamp(),study=record()))
 print(v.sha(H/'frozen.json'))
def expected(p,prev_current):
 # Regeneration may supply another actuator in the SAME group only.
 # Do not extrapolate an overvoltage model, clamp negative drop at zero.
 current=prev_current+p['idle']
 if p['shared']:return np.full(14,max(5.4,7.4-p['group']*max(float(np.sum(current)),0.)))
 outbound=mapping@current
 source=np.asarray(p['rail'])-p['group']*np.maximum(outbound,0.)
 return np.maximum(5.4,source[groups]-p['leaf']*np.maximum(current,0.))
def install(bot,tag,out):
 b=bot.bam;act=b.model.actuator
 assert bot.names[5].startswith('neck')and bot.names[-1].startswith('right')
 assert np.array_equal(b.act_indexes,np.arange(14))
 assert act.vin==7.4 and b.vin_drop_resistance==.1 and b.vin_min==5.4 and act.max_current is None
 params=profiles[tag]
 original=b.update
 if not params['shared']:
  b.vin_drop_resistance=None
  bound=np.array(params['rail'])[groups]*b.model.kt.value/b.model.R.value
  bot.m.actuator_forcerange[:]=np.c_[-bound,bound]
 out['known']=dict(kt=b.model.kt.value,R=b.model.R.value,names=bot.names,bound=bot.m.actuator_forcerange[:,1].tolist())
 def instrument():
  duty=getattr(act,'duty_cycle',None)
  motor=bot.d.qfrc_actuator[b.dof_indexes]/b.model.kt.value
  pwm=duty if duty is not None else np.zeros(14)
  # Use BAM's own operation order to reproduce the reference exactly.
  prev=(pwm*bot.d.qfrc_actuator[b.dof_indexes])/b.model.kt.value
  voltage=expected(params,prev)
  out['observations'].append(np.r_[bot.d.time,pwm,motor,voltage])
  old=act.vin
  if not params['shared']:act.vin=voltage
  try:
   original()
   if not np.allclose(b.control,voltage*act.duty_cycle,rtol=0.,atol=2e-15):raise RuntimeError('voltage was not applied')
  finally:act.vin=old
 b.update=instrument
def reference(form,settings):
 if form=='roll':
  src=js(plan[form]);sub=R/'supply_roll'/'dev'/src['candidate']
 else:
  src=js(plan[form]);sub=R/'supply_trial'/'development'/src['case']['selected']
 p=sub/'740'/f'queue_{v.plan[form]}_mix6_914_fusion_jpeg_{form}.npz'
 assert js(p.with_suffix('.json'))['transport']['settings']==settings
 return p
def run(stage,tag,form,seed):
 data=readseal();assert [tag,form,seed] in data['program'][stage]
 settings=data['gait'][form];q.PLANS[v.plan[form]]=replace(q.PLANS[v.plan[form]],**settings)
 assert asdict(q.PLANS[v.plan[form]])==settings
 series=f'{stage}/{tag}'
 target=H/series/'740'
 target.mkdir(parents=True,exist_ok=True)
 prefix=target/f'queue_{v.plan[form]}_mix6_{seed}_fusion_jpeg_{form}'
 if prefix.with_suffix('.power.json').exists():
  assert js(prefix.with_suffix('.power.json'))['study']==v.sha(H/'frozen.json')
  return
 if tag!='reference':
  done=H/'pilot'/'reference'/'740'/f'queue_{v.plan[form]}_mix6_914_fusion_jpeg_{form}.power.json'
  assert all(js(done)['reproduced'].values())
 v.write(prefix.with_suffix('.started.json'),dict(at=v.stamp(),seed=seed,scenario=tag,study=v.sha(H/'frozen.json')))
 factory=plant._ft_factory;standard=factory()
 capture={'observations':[]}
 def new(ft,vin):
  b=standard(ft,vin=vin)
  # Original runner checks force bounds before the numerical loop. Activate the
  # split voltages at the first command to keep that check independent.
  first=b.bam.update
  def once():
   b.bam.update=first;install(b,tag,capture);b.bam.update()
  b.bam.update=once
  return b
 plant._ft_factory=lambda:new
 try:v.runner(7.4,form,seed,series=series)
 finally:plant._ft_factory=factory
 arr=np.array(capture.pop('observations'));assert arr.shape[1]==43 and np.isfinite(arr).all()
 pwm,motor,voltage=np.split(arr[:,1:],3,axis=1)
 i=pwm*motor+profiles[tag]['idle']
 currents=i@mapping.T
 ref=None
 traj=prefix.with_suffix('.npz')
 with np.load(traj)as a:
  assert np.allclose(a['trace'][:-1,0],arr[:,0],rtol=0,atol=1e-9)
  if tag=='reference':
   with np.load(reference(form,settings))as b:
    ref={k:bool(np.array_equal(a[k],b[k])) for k in ['trace','input_frame','target_rad','frame_step','rgb']}
    assert all(ref.values()),ref
 out=prefix.with_suffix('.power.npz')
 np.savez_compressed(out,t=arr[:,0],duty_previous=pwm,motor_A_previous=motor,voltage=voltage,rail_A_est=currents)
 meta=js(prefix.with_suffix('.done.json'))
 brief=dict(study=v.sha(H/'frozen.json'),stage=stage,scenario=tag,form=form,seed=seed,model=capture['known'],reproduced=ref,steps=len(arr),
      peak_A=currents.max(0).tolist(),average_A=currents.mean(0).tolist(),minimum_A=currents.min(0).tolist(),
      branch_min_V=[float(np.min(voltage[:,groups==g]))for g in (0,1,2)],trajectory=meta,sha256=v.sha(out))
 v.write(prefix.with_suffix('.power.json'),brief)
 print('FINISHED',stage,tag,form,seed,meta['accepted'],meta['max_mm'],meta['home_mm'],flush=True)
if __name__=='__main__':
 if sys.argv[1]=='freeze':lock()
 else:
  for stage in sys.argv[1:]:
   for tag,f,s in stages[stage]:run(stage,tag,f,s)


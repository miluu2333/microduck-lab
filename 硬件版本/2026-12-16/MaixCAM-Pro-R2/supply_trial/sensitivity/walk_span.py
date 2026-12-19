"""Offline cross-voltage check. No re-estimation or tuning between cases."""
import volts as v
v.init()
from dataclasses import replace,asdict
import sys,json
import duck_env,precision_lap
import queue_bridge as q
import numpy as np
from pathlib import Path
plan=v.HOME.parent/'frozen-walk.json'
lock=v.HOME/'sealed.json'
def read(p):return json.loads(p.read_text('utf8'))
def setup():
 config=read(plan)['case']
 assert v.environment()==read(v.HOME/'protocol.json')['setup']
 return dict(seed=914,voltages=[7.4,7.02,7.65,7.25,7.55],parameter=config['settings'],plan=v.sha(plan),source=v.sha(Path(__file__)),frozen=v.sha(v.HOME/'protocol.json'),ref=config['selected'])
if sys.argv[1]=='freeze':
 v.write(lock,dict(at=v.stamp(),setting=setup()))
 print(v.sha(lock))
elif sys.argv[1]=='run':
 setup0=read(lock)['setting']
 q.PLANS['walkhip2']=replace(q.PLANS['walkhip2'],**setup0['parameter'])
 for vin in setup0['voltages']:
  assert setup0==setup()
  group=f'{round(100*vin):03d}'
  prefix=v.HOME/'matched'/group/'queue_walkhip2_mix6_914_fusion_jpeg_walk'
  prefix.parent.mkdir(parents=True,exist_ok=True)
  v.write(prefix.with_suffix('.started.json'),dict(at=v.stamp(),lock=v.sha(lock),form='walk',vin=vin))
  v.runner(vin,'walk',914)
  assert read(prefix.with_suffix('.json'))['transport']['settings']==setup0['parameter']
  if vin==7.4:
   prior=v.HOME.parent/'development'/setup0['ref']/group/prefix.with_suffix('.npz').name
   with np.load(prior)as a,np.load(prefix.with_suffix('.npz'))as b:
    check={key:bool(np.array_equal(a[key],b[key]))for key in ('trace','rgb','input_frame','target_rad','frame_step')}
   assert all(check.values())
   v.write(v.HOME/'replay.json',dict(prior=v.sha(prior),now=v.sha(prefix.with_suffix('.npz')),same=check))
  print('checked',vin,flush=True)
else:raise ValueError(sys.argv[1])

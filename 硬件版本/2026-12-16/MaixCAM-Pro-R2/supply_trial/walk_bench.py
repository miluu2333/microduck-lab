"""Walk candidates for the private 7.40 V offline bench. Keep blind cases until freeze."""
import volts as v
v.init()
from dataclasses import asdict,replace
import sys,json
import duck_env,precision_lap
import queue_bridge as q
import locomotion
from pathlib import Path
base=q.PLANS['walkhip2']
seeds=[320773,606439,767197,884231]
batches={'b01':dict(amp=.14,lift=.155,slow=.76,brake=.55),
         'b02':dict(amp=.135,lift=.16,slow=.75,brake=.55),
         'b03':dict(amp=.145,lift=.16,slow=.76,brake=.55),
         'b04':dict(amp=.15,lift=.1675,hip=9.,slow=.74,brake=.55),
         'b05':dict(amp=.135,lift=.15,hip=10.,slow=.76,brake=.55),
         'b06':dict(amp=.14,lift=.16,hip=10.,slow=.77,brake=.55),
         'b07':dict(amp=.145,lift=.165,hip=10.,slow=.75,brake=.55),
         'b08':dict(amp=.1425,lift=.16,hip=11.,slow=.75,brake=.55),
         'b09':dict(amp=.15,lift=.17,hz=5.8,slow=.75,brake=.55),
         'base':dict()}
bench=v.HOME/'frozen-walk.json'
def activate(code):
 q.PLANS['walkhip2']=replace(base,**batches[code])
 return asdict(q.PLANS['walkhip2'])
def case(code):
 assert v.environment()==json.loads((v.HOME/'protocol.json').read_text('utf8'))['setup']
 return dict(selected=code,settings=activate(code),voltage=7.4,sensor='fusion_jpeg',actuation='mix6',form='walk',
             predeclared_seeds=seeds,requirements='all 5 ms samples |distance to centre| <= 5 mm and all home radii after final positive crossing <=5 mm, end at rest >=4 s',
             sha256={str(p):v.sha(p)for p in (Path(__file__),v.HOME/'protocol.json',locomotion.HD)})
def test(series,code,seed,vin):
 assert vin in v.test_volts and vin>6.
 settings=activate(code)
 print('start',series,code,seed,vin,settings,flush=True)
 v.runner(vin,'walk',seed,series=series)
 out=v.HOME/series/str(round(100*vin))/f'queue_walkhip2_mix6_{seed}_fusion_jpeg_walk'
 assert json.loads(out.with_suffix('.json').read_text('utf8'))['transport']['settings']==settings
 print('end',code,seed,vin,json.loads(out.with_suffix('.done.json').read_text('utf8')),flush=True)
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='develop':
  assert not bench.exists()
  for s in sys.argv[2:]:
   key,seed,volts=(s.split(':')+['914','7.4'])[:3] if s.count(':')==0 else (s.split(':')+['7.4'])[:3]
   assert int(seed) not in seeds
   test('development/'+key,key,int(seed),float(volts))
 elif cmd=='freeze':
  k=sys.argv[2]
  v.write(bench,dict(frozen=v.stamp(),case=case(k)))
  print(v.sha(bench))
 elif cmd=='holdout':
  chosen=json.loads(bench.read_text('utf8'))['case']
  k=chosen['selected']
  assert case(k)==chosen
  for seed in seeds:
   v.write(v.HOME/f'walk-{seed}.started.json',dict(t=v.stamp(),freeze=v.sha(bench),seed=seed))
   test('holdout',k,seed,7.4)
 else:raise ValueError(cmd)

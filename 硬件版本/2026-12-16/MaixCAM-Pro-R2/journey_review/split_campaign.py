"""Four pre-registered paired seeds independent of the old mission and feeder trials."""
import sys
from split_core import j,v,profile,hold
j.seeds=[450331,940543,801857,211891]
def plan():
 return dict(study=j.sealed('ratio'),tasks=[[s,f] for s in j.seeds for f in ['walk','roll']],profile=profile,hold=hold,
    guard='Same body. Full 4 s physical speed < 5 mm/s and both errors <= 5 mm. No reruns or selection.')
def confirm():
 q=j.js(j.FROZEN);q.pop('at')
 assert q==plan()
 return q
if sys.argv[1]=='dev':
 j.run(sys.argv[2],914,'ratio','dev')
elif sys.argv[1]=='freeze':
 assert not (j.HERE/'held').exists()
 for f in ('walk','roll'):
  r=j.check_sample(j.HERE/'dev'/'ratio'/f'{f}_914')
  assert all(r['split']['reproduced'].values())
 assert not set(j.seeds)&{914,511,320773,606439,767197,884231,604213,312523,791363,835237,302083,844903,262741,558029,341089,761221,640343,970031}
 v.write(j.FROZEN,dict(at=v.stamp(),**plan()))
 print(j.sha(j.FROZEN))
elif sys.argv[1]=='run':
 s,f=int(sys.argv[2]),sys.argv[3]
 assert [s,f]in confirm()['tasks']
 j.run(f,s,'ratio','held')
elif sys.argv[1]=='check':
 for s,f in confirm()['tasks']:
  d=j.HERE/'held'/'ratio'/f'{f}_{s}'
  assert j.js(d/'start.json')['lock']==j.sha(j.FROZEN)
  r=j.check_sample(d)
  print(f,s,r['joint_pass'],r['line_peak_mm'],r['finish_peak_mm'],r.get('assessment',{}).get('max_mm'),r.get('assessment',{}).get('max_speed_mm_s'))
else:raise ValueError(sys.argv[1])


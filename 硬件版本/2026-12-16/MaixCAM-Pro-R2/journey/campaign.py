"""Four new paired seeds, one clean simulator process per case. One attempt per seed."""
from pathlib import Path
import sys
import journey as j
v=j.v
j.seeds=[302083,844903,262741,558029]
base_files=j.assets
def files():
 m=base_files()
 for p in [Path(__file__).resolve(),j.m.APP/'brain'/'smol_vlm.py',j.ROOT/'dock_local'/'sensor.py',j.ROOT/'precision'/'fine_return.py',
           j.ROOT/'dock_local'/'bootstrap.py',j.ROOT/'dock_anchor'/'paths.py']:
  m[str(p)]=j.sha(p)
 return m
j.assets=files
if sys.argv[1]=='freeze':
 assert not (j.HERE/'held').exists()
 data=j.sealed('ratio')
 assert not set(j.seeds)&{914,511,320773,606439,767197,884231,604213,312523,791363,835237}
 v.write(j.FROZEN,dict(at=v.stamp(),study=data,tasks=[(s,f) for s in j.seeds for f in ['walk','roll']],guard='same body, continuity and all trials required'))
 print(j.sha(j.FROZEN))
elif sys.argv[1]=='run':
 s,f=int(sys.argv[2]),sys.argv[3]
 record=j.js(j.FROZEN)
 assert [s,f]in record['tasks']and record['study']==j.sealed('ratio')
 j.run(f,s,'ratio','held')
elif sys.argv[1]=='check':
 locked=j.js(j.FROZEN);assert locked['study']==j.sealed('ratio')
 for s,f in locked['tasks']:
  d=j.HERE/'held'/'ratio'/f'{f}_{s}'
  assert j.js(d/'start.json')['lock']==j.sha(j.FROZEN)
  r=j.check_sample(d)
  print(f,s,r['joint_pass'],r['line_peak_mm'],r['finish_peak_mm'],r.get('assessment',{}).get('max_mm'))
else:raise ValueError(sys.argv[1])


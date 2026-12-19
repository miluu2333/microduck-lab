from cu5 import *
from emit5 import render
a=normalize('refine13',include_detached=True);b=Board();b.obs=[o for o in a.obs if o['ty']not in ['poured','spoke']]
b.fill('SERVO_TX',2,(13.54,13.588),(13.76,13.368),(13.88,13.368),(14.47,13.958),(14.47,14.26),(14.228,14.502),(13.792,14.502),(13.54,14.25))
p=b.add[0];z=p['geom']
print('rolled-in',[(o['key'],o['geom'].difference(z).area)for o in b.obs if o['ty']in ('td','detached')and o['l']==2 and o['n']=='SERVO_TX' and o['geom'].intersects(z)])
assert all(z.covers(o['geom'])for o in b.obs if o['key']=='453e2bee044f101d')
print('nearest',min((o['geom'].distance(z),o['n'],o['ty'])for o in b.obs if o['l']in (2,12)and o['n']!='SERVO_TX'))
assert not b.check(strict=.27)
fn,payload=render(p)
save('joint14.book.json',dict(version=1,meta=dict(name='joint14',project=pr,doc=pcb),steps=[dict(id='s0001',action=fn,payload=payload)]))


from cu5 import *
from emit5 import render,find
def refine(tag='refine13'):
 base='return12';board0=normalize(base,include_detached=True)
 ll=board0.cu['lines']
 ix=[8,9,10,102,33,34,35,45,46,110,111,47,48,49,50,51,54,55]
 ids=[ll[i]['primitiveId']for i in ix]
 assert Counter(ll[i]['net']for i in ix)==Counter({'MAIX_UART1_RX':4,'SERVO_IO':3,'SERVO_TX':4,'MAIX_3V3':7})
 assert all(not ll[i]['locked'] for i in ix)
 vid='dc8fa191733851da'
 via=next(x for x in board0.cu['vias']if x['primitiveId']==vid)
 assert via==c['vias'][0]and via['net']=='SERVO_TX'and not via['locked']
 obs=[o for o in board0.obs if o['key']not in (ids+[vid])and o['ty']not in ['spoke','poured']]
 b=Board();b.obs=obs
 t=b.line
 def get(i,x=0):return txy(ll[i])[x]
 m=get(102);x,y=centers['R3.1']
 mid=(x,m[1])
 t('MAIX_UART1_RX',1,.254,get(8),(9.724,get(8)[1]+get(8)[0]-9.724),'f',mid)
 t('MAIX_UART1_RX',1,.254,mid,m)
 a=get(33);z=get(35,1)
 t('SERVO_IO',1,.254,a,(a[0]+13.425-a[1],13.425),'f',z)
 vx=get(45)[0]
 hh=b.via('SERVO_TX',vx,14.116)
 t('SERVO_TX',1,.254,get(45),hh)
 t('SERVO_TX',2,.254,hh,get(111,1))
 a=get(54);z=get(51,1)
 t(ma,1,.254,a,(a[0]+a[1]-9.54,9.54),'f',z)
 assert not b.check(warn=True)
 b1=Board();b1.obs=b.obs+[i for i in board0.obs if i['ty']in ('poured','spoke')]
 assert not b1.touch()
 for o in b.add:
  print(o['ty'],o['n'],o['d'],min((round(i['geom'].distance(o['geom']),5),i['n'],i['ty'])for i in b.obs if o['n']!=i['n'] and(i['l']==12 or o['l']==12 or i['l']==o['l'])))
 print('via ring',P(hh).distance(precise('U1.2'))-.305)
 book=dict(version=1,meta=dict(name=tag,project=pr,doc=pcb),steps=[])
 def step(fn,p):book['steps'].append(dict(id='s%04d'%(len(book['steps'])+1),action=fn,payload=p))
 step('pcb.route.delete',dict(primitiveIds=ids,kind='track'))
 step('pcb.route.delete',dict(primitiveIds=[vid],kind='via'))
 for o in b.add:
  a,p=render(o);assert not find(read(base+'.json'),o['ty'],p)
  step(a,p)
 save(tag+'.book.json',book);b.dump(tag+'.design.json')
if __name__=='__main__':refine()


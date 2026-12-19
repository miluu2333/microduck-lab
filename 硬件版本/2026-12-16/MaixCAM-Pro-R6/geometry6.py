from edit6 import *
def checkreplace(p,prior):
 z=items(prior,p);old=items('base',p)
 assert set(z)==set(old)
 assert wires(p)==wires(p,prior)
 for r,c in z.items():
  d=old[r]
  assert uid(c)==uid(d)==before[r]['props']['Unique ID']
  if r not in changes[p]:assert c['primitiveId']==d['primitiveId'] and xy(c)==xy(d);continue
  dev=lib[changes[p][r]]
  assert c['supplierId']==dev['number']and c['manufacturerId']==dev['mpn']and c['footprint']['name']==dev['footprint']and c['otherProperty']['Value']==dev['val']and c['name']=='={Value}'
def task(p,prior,tag):
 checkreplace(p,prior);pl=book(p,tag)
 z=items(prior,p);old=items('base',p)
 for r in changes[p]:
  c=z[r]
  if r in ('C17','C27'):
   assert c['x']==120 and c['y']==390
   if xy(c)==xy(old[r]):continue
   assert c['rotation']==90 and xy(c)=={'1':(120,370),'2':(120,410)}
   push(pl,'component.modify',primitiveId=c['primitiveId'],preserveInstance=True,patch=dict(rotation=270,x=120,y=390))
  elif r in ('RP1','RP2'):
   assert xy(c)=={'1':(1025,315),'2':(1005,295),'3':(1025,275)}
   push(pl,'component.modify',primitiveId=c['primitiveId'],preserveInstance=True,patch=dict(x=1010,y=295))
  else:assert xy(c)==xy(old[r])
 save(tag+'.book.json',pl)
if __name__=='__main__':task(*sys.argv[1:])

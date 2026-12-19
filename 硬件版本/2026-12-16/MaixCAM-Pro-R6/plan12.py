from header12 import *
assert not check()
def plan(tag):
 pl=dict(version=1,meta=dict(name=tag,project=project,doc=pcb),steps=[])
 def step(action,**p):pl['steps'].append(dict(id='s%03d'%(len(pl['steps'])+1),action='pcb.'+action,payload=p))
 if tag=='move12':
  step('via.create',**via)
  step('route.delete',primitiveIds=[vg['primitiveId']],kind='via')
  step('route.delete',primitiveIds=ids,kind='track')
  step('component.modify',primitiveId=old['J2']['primitiveId'],patch=dict(x=X,y=Y,rotation=180))
  step('component.modify',primitiveId=old['J7']['primitiveId'],patch=dict(x=P,y=Q))
 else:
  for n,l,w,pts in routes:
   for a,b in zip(pts,pts[1:]):step('line.create',net=n,layer=l,lineWidth=w,startX=a[0],startY=a[1],endX=b[0],endY=b[1])
 save(tag+'.book.json',pl)
for t in ['move12','links12']:plan(t)

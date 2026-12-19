from switch9 import *
def finish():
 d=items('ctrl9',p);u=d['U7'];sw=d['SW1']
 assert u['rotation']==270 and set(d)==set(old)
 pl=book(p,'end9')
 for r,temp in zip(target,['U7009','SW9001']):
  c=d[r];o=old[r]
  assert c['supplierId']==dev['number']and c['uniqueId']==o['uniqueId']and c['footprint']['name']==dev['footprint']
  print(r,xy(c),c['rotation'],c['name'],[v['pinNumber']for v in c['pins']if v['noConnected']])
  if c['rotation']!=o['rotation']:
   assert r=='SW1'and c['rotation']==270
   push(pl,'component.modify',primitiveId=c['primitiveId'],preserveInstance=True,patch=dict(rotation=90,x=745,y=540))
  else:assert all(xy(c)[k]==v for k,v in xy(o).items())
  nc={'4','5'}if r=='U7'else {'3','4','5'}
  current={v['pinNumber']for v in c['pins']if v['noConnected']}
  assert current<=nc
  if nc-current:
   push(pl,'component.modify',primitiveId=c['primitiveId'],patch=dict(designator=temp))
   push(pl,'pin.set_no_connect',designator=temp,pins=sorted(nc-current),noConnected=True)
   push(pl,'component.modify',primitiveId=c['primitiveId'],patch=dict(designator=r))
 push(pl,'wire.create',points=[[765,530],[840,530]],net='FAN_5V')
 push(pl,'wire.create',points=[[765,540],[865,540]],net='VCC5V0_SYS')
 save('end9.book.json',pl)
if __name__=='__main__':finish()

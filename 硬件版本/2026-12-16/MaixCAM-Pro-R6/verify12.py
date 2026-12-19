from header12 import *
import sys
from collections import Counter
def verify(tag,final):
 d=read(tag+'.json');a=parts(d);c2=d['copper']
 assert not d.get('partial') and all(d[k]==data[k]for k in ['outline','rules','project','copperLayers'])
 print('changed', [r for r in old if old[r]!=a[r]],len(c2['lines']),len(c2['vias']))
 assert set(a)==set(j)
 for r,v in j.items():
  u=a[r]
  for k in ['x','y','rotation','layer','primitiveId','device']:assert (abs(u[k]-v[k])<1e-7 if k in ("x","y") else u[k]==v[k]),(r,k,u[k],v[k])
  assert pads(u).keys()==pads(v).keys()
  for i,p in pads(v).items():
   q=pads(u)[i];assert p['net']==q['net'] and math.dist([p['x'],p['y']],[q['x'],q['y']])<.15,(r,i,p,q)
 for k in ['arcs','fills','regions','pours']:
  print(k,c[k]==c2[k])
 def key(v):return tuple(sorted((k,round(s,4)if isinstance(s,float)else s)for k,s in v.items()if k not in ['locked','primitiveId']))
 for k,remove,new in [('lines',ids,[x['payload'] for x in read('links12.book.json')['steps']] if final else []),('vias',[vg['primitiveId']],[via])]:
  exp=Counter(key(v)for v in c[k]if v['primitiveId']not in remove)+Counter(map(key,new))
  got=Counter(map(key,c2[k]))
  assert exp==got,(k,list((exp-got).items())[:2],list((got-exp).items())[:2])
 print('geometry OK')
if __name__=='__main__':verify(sys.argv[1],len(sys.argv)>2)

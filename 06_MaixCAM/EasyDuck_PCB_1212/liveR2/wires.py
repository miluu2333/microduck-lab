from base import *
def wires(u):
 t=docs[u];w=collections.defaultdict(list)
 for i,d in t['LINE'].items():w[d.get('lineGroup')].append((d['startX'],-d['startY'],d['endX'],-d['endY']))
 return w
if __name__=='__main__':
 for u in [aux,ttl,head]:
  for k,v in wires(u).items():
   if u==head and all(x[0]<985 for x in v) or u==ttl and all(x[1]>470 for x in v):continue
   print(k,at(docs[u])[k].get('NET',''),*v)
 print([(v.get('value'),v.get('x'),-v.get('y',0))for v in docs[aux]['TEXT'].values()]);print(docs[aux]['WIRE'].get(next(iter(wires(aux)))))

from view12 import *
assert pcb in archive('pre12')
assert not check()
shutil.copyfile('pre12.epro2',out/'Before-J2.epro2')
assert sha(out/'Before-J2.epro2')==sha('pre12.epro2')
from collections import defaultdict
edges=defaultdict(set)
for z in read('links12.book.json')['steps']+[dict(payload=c['lines'][117])]:
 v=z['payload']
 a,b=[(v['net'],v[k+'X'],v[k+'Y'])for k in ('start','end')]
 edges[a].add(b);edges[b].add(a)
def connected(a,b):
 done=set();stack=[a]
 while stack:
  x=stack.pop()
  if x in done:continue
  done.add(x);stack.extend(edges[x])
 return b in done
for a,b in pairs+[(11,1),(12,2)]:
 n=pads(j['J2'])[a]['net']
 assert connected((n,*pt('J2',a)),(n,*pt('J7',b)))
assert connected(('MAIX_3V3',859.8855,219.6841),('MAIX_3V3',*pt('J7',2)))
save(out/'offline-plan.json',dict(status='Offline only - not applied',project=project,document=pcb,sourceSemanticSha256=data['semanticSha256'],sourceArchiveSha256=sha('pre12.epro2'),stages=[read(t+'.book.json') for t in ['move12','links12']]))
print('all signal and power paths present')

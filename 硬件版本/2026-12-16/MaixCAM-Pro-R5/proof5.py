from cu5 import *
import networkx as nx
def proof(b,tag,save1=True):
 viaobj={o['key']:o for o in b.obs if o['ty']=='via'}
 dk=drills|{k:P(o['d'][0]).buffer(o['d'][2]/2,quad_segs=32) for k,o in viaobj.items()}
 lands={k:precise(k)for k in pads}|{k:o['geom']for k,o in viaobj.items()}
 nets0=sorted(k for k in nets if k)
 geo=defaultdict(list);length=Counter()
 for o in b.obs:
  if not o['n']:continue
  for k in layer(o['l']):geo[o['n'],k].append(o['geom'])
  if o['ty']=='line':length[o['n']]+=math.dist(*o['d'][:2])
 result=[];sheets={};bridges=[]
 for n in nets0:
  bar=nets[n]+[k for k,m in viaobj.items()if m['n']==n]
  graph=nx.Graph()
  outer=sh.union_all([dk[k] for k in bar if k in dk])
  area={};via={};metal=defaultdict(dict)
  for la in layers:
   outline=sh.union_all(geo[n,la])
   s=sh.difference(outline,outer)
   sheets[n,la]=s
   area[la]=round(s.area,5)
   parts=[a for a in sh.get_parts(s)if a.area>1e-10]
   for k,piece in enumerate(parts):
    graph.add_node((la,k),a=piece.area)
    sh.prepare(piece)
    for z in bar:
     if z not in dk and ly[z]!=la:continue
     if sh.intersects(piece,lands[z]) and piece.intersection(lands[z]).area>1e-6:
      graph.add_edge(z,(la,k));metal[z][la]=k
   for z in bar:
    if z in dk or ly[z]==la:assert la in metal[z],(z,la,n)
  for z in bar:
   if z in dk:
    assert len(metal[z])==4
    bridges.append(z)
  components=list(nx.connected_components(graph))
  pinsets=[sorted(x for x in cluster if type(x)==str and x in pads)for cluster in components]
  if len(components)!=1:print('open',n,len(components),[(cs[:5],sum(graph.nodes[q].get('a',0) for q in comp))for comp,cs in zip(components,pinsets)][:8])
  assert set(itertools.chain.from_iterable(pinsets))==set(nets[n])
  result.append(dict(net=n,pins=sorted(set(k.removesuffix('b')for k in nets[n])),physicalPads=sorted(nets[n]),vias=len(bar)-len(nets[n]),length_mm=round(length[n],5),area_mm2=area,regions=len(components),pad_groups=sum(bool(s1)for s1 in pinsets)))
 print('status',len(result),sum(z['pad_groups']for z in result),sum(z['regions']for z in result),'layer bridges',len(bridges),'vias',len(viaobj),'logical pins',sum(len(z['pins'])for z in result),'tracks',round(sum(length.values()),2))
 if save1:save(tag+'-after-drill.json',result)
 return result,sheets
def kcheck(b,verbose=True):
 out={}
 for n,shunt,term,control in [(pa,'R27.1','U4.17','L1.2'),(pb,'R28.1','U5.17','L2.2'),(R,'R27.2','U4.18','U2.2'),(R,'R28.2','U5.18','U2.2')]:
  test=[o for o in b.obs if o['n']==n and o['key']!=shunt and o['ty']!='td']
  graph=nx.Graph();graph.add_nodes_from(m['key'] for m in test)
  for i,p in enumerate(test):
   for q in test[:i]:
    if p['l']!=q['l']and 12 not in (p['l'],q['l']):continue
    if p['geom'].intersects(q['geom']):graph.add_edge(p['key'],q['key'])
  comp=nx.node_connected_component(graph,term)
  visited=[o for o in test if o['key']in comp]
  keys=[t['key'] for t in visited if t['ty']=='pad']
  touched=[o for o in visited if o['l']in (12,ly[shunt])and o['geom'].intersects(precise(shunt))]
  away=not nx.has_path(graph,control,term)
  out[term]=dict(net=n,land=shunt,sole_connection_to_power=away,branch=keys,contact_count=len(touched),widths=sorted(set(round(o['d'][2],4)for o in visited if o['ty']=='line')),via_count=sum(o['ty']=='via'for o in visited))
  if verbose:print(shunt,term,keys,away,len(touched))
 return out
if __name__=='__main__':
 tag=sys.argv[1];b=normalize(tag);z=proof(b,tag);save(tag+'-kelvin.json',kcheck(b));save(tag+'-via-contacts.json',via_contacts(b))


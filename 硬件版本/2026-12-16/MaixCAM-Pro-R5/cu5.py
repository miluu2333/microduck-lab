from foot5 import *
from emit5 import verify_doc
def polyfine(src,sign=1,deg=1.25):
 out=[tuple(src[:2])];i=2
 while i<len(src):
  if src[i]=='L':i+=1;continue
  if src[i]=='ARC':
   out+=arcpts(*out[-1],*src[i+2:i+4],sign*src[i+1],deg=deg);i+=4
  else:
   assert type(src[i])!=str,src[i];out.append(tuple(src[i:i+2]));i+=2
 return [(x*u,y*u) for x,y in out]
def pourgeo(f):
 a=[polyfine(r) for r in f['source']]
 if f['fill']:
  assert f['geometryKind']=='filled-complex-polygon'
  z=Poly(a[0],a[1:])
  if not z.is_valid:
   z=sh.symmetric_difference_all([Poly(s).buffer(0)for s in a])
  assert z.is_valid
  return z
 else:
  assert f['geometryKind']=='stroked-thermal-spoke-path'
  return sh.union_all([LS(k).buffer(f['lineWidth']*u/2,quad_segs=32)for k in a])
def normalize(tag,partial=False,include_detached=False,verbose=True):
 rr=read(tag+'.json');verify_doc(rr);co=rr['copper']
 assert {v['primitiveId']for v in co['pours']}=={v['pourPrimitiveId']for v in co['poured']}
 b=Board();b.obs=[o for o in b.obs if o['ty']=='pad'];b.detached=[];b.cu=co
 for oo in b.obs:oo.update(geom=precise(oo['key']),d=centers[oo['key']])
 def obj(t,z,k,n,la,geom):
  assert geom.is_valid and geom.area>0,(k,t,n,geom.area)
  b.obs.append(geomobj(t,n,la,z,geom,k,'live',True))
 for v1 in co['lines']:
  p,q=txy(v1);w=v1['lineWidth']*u
  obj('line',[p,q,w],v1['primitiveId'],v1['net'],v1['layer'],linegeo(p,q,w))
 src=read_export(tag+'.epro2')['docs'][pcb]['rows']
 vd=kind('VIA',src)
 assert len(vd)==len(co['vias'])
 for y,vv in vd.items():
  p=vv['centerX']*u,vv['centerY']*u;od=vv['viaDiameter']*u;dr=vv['holeDiameter']*u
  obj('via',[p,od,dr],y,vv['netName'],12,P(p).buffer(od/2,quad_segs=48))
 for f in co['fills']:
  if f['layer']==12:continue
  path=polyfine(f['source']);obj('fill',path,f['primitiveId'],f['net'],f['layer'],Poly(path).buffer(f['lineWidth']*u/2))
 ids={v['primitiveId']:v['net']for v in pads.values()}|{v['primitiveId']:v['net']for k in ['lines','vias','fills']for v in co[k]}
 for key,t in kind('TEARDROP',src).items():
  attached=all(p in ids for p in t['refs'])
  if not attached:
   b.detached.append(t)
   if not include_detached:continue
  if attached:assert all(ids[p]==t['netName']for p in t['refs']),(key,t['refs'])
  path=polyfine(t['path'])
  z=Poly(path).buffer(0)
  if z.area>0:obj('td'if attached else 'detached',t['refs'],key,t['netName'],t['layerId'],z)
 for q in co['poured']:
  for f in q['fills']:
   z=pourgeo(f)
   for i,geo1 in enumerate(sh.get_parts(z)):
    obj('poured'if f['fill']else 'spoke',q['primitiveId'],f['id']+'_'+str(i),q['net'],q['layer'],geo1)
 if verbose:print(tag,len(b.obs),Counter(o['ty']for o in b.obs),'outdated refs',len(b.detached))
 return b
def distances(b,limit=.25,verbose=True):
 obs=b.obs
 ix=sh.STRtree([o['geom']for o in obs])
 spacing=[]
 for i,o in enumerate(obs):
  p=o['geom']
  for j in ix.query(p,predicate='dwithin',distance=limit):
   if j>=i:continue
   q=obs[j]
   if o['l']!=12 and q['l']!=12 and o['l']!=q['l']:continue
   if o['n']==q['n'] and o['n']:continue
   d1=q['geom'].distance(p)
   spacing.append((round(d1,6),objname(o),objname(q),o['ty'],q['ty']))
 spacing.sort()
 if verbose:
  print('shorts',sum(1 for s in spacing if s[0]<=.00001),'under 0.14 mm',sum(1 for s in spacing if s[0]<.14),'min',spacing[:6])
  print('edge',min((round(o['geom'].distance(board.boundary),6),objname(o))for o in obs))
  print('hole',min((round(o['geom'].distance(z),6),objname(o),i)for o in obs for i,z in enumerate(holes)))
 return spacing
def clearances(b,verbose=False):
 geo_by=defaultdict(list)
 for i in b.obs:
  for ll in layer(i['l']):geo_by[ll,i['n']].append(i['geom'])
 return {k:sh.union_all(z)for k,z in geo_by.items()}
def copper_info(b):
 for t in b.obs:
  if t['ty']=='poured':
   z=t['geom']; print(t['l'],t['n'],round(z.area,2),nums(z.bounds))
def via_contacts(b,report=True):
 copper=[t for t in b.obs if t['ty']in ['pad','fill','line','poured','spoke']]
 q=sh.STRtree([o['geom']for o in copper]);contacts={}
 for s0 in b.obs:
  if s0['ty']!='via':continue
  others=defaultdict(list)
  for j in q.query(s0['geom'],predicate='intersects'):
   o=copper[j]
   if o['n']!=s0['n']:continue
   if o['geom'].intersection(s0['geom']).area<.001:continue
   for ll in layer(o['l']):
    others[ll].append(o['ty'])
  contacts[s0['key']]=dict(net=s0['n'],mm=s0['d'][0],layers=dict(others))
 if report:
  print('via layers',Counter(len(z['layers'])for z in contacts.values()),'singles',[(z['net'],nums(z['mm']),list(z['layers'])) for z in contacts.values() if len(z['layers'])<2][:10])
 return contacts
if __name__=='__main__':
 q=sys.argv[1];b=normalize(q,include_detached='--all'in sys.argv);fail=b.touch();via_contacts(b);sp=distances(b)
 if '--areas'in sys.argv:copper_info(b)


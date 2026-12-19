from routing import *
def mil(x):return round(float(x)/u,4)
def conv(p):return [mil(x)for x in p]
def verify_doc(a):
 assert not a.get('partial') and a['copper']['availability']==c['availability']
 for k in ('components','outline','silk','copperLayers','rules','project'):assert a[k]==d[k],k
 for i in ('regions','arcs'):assert a['copper'][i]==c[i]
 assert all(x in a['copper']['fills']for x in c['fills'])
def render(o):
 ty=o['ty'];n=o['n'];p=o['d'];lyr=o['l']
 a=dict(net=n)
 if ty=='line':
  x,y=conv(p[0]);X,Y=conv(p[1]);a.update(startX=x,startY=y,endX=X,endY=Y,layer=lyr,lineWidth=mil(p[2]))
 elif ty=='via':
  x,y=conv(p[0]);a.update(x=x,y=y,diameter=mil(p[1]),holeDiameter=mil(p[2]))
 elif ty=='fill':a.update(layer=lyr,points=list(map(conv,p)),fillMode='solid',lineWidth=.2)
 else:raise ValueError(ty)
 return 'pcb.'+ty+'.create',a
def pourp(o):return 'pcb.pour.create',dict(net=o['n'],layer=o['l'],points=list(map(conv,o['xy'])),fill='solid')
def samekey(p,g):
 return all(abs(float(p[k])-g[k])<.00035 for k in p if k in g and isinstance(p[k],(float,int)))
def keyshape(t):
 return [[float(m['x']),float(m['y'])] for m in []]
def match(ty,p,x):
 if p['net']!=x['net']:return False
 if ty=='via':
  return abs(p['x']-x['x'])<.0003 and abs(p['y']-x['y'])<.0003 and round(p['diameter'])==x['diameter'] and round(p['holeDiameter'])==x['holeDiameter']
 if not samekey(p,x):
  if ty!='line' or not samekey(dict(p,startX=p['endX'],startY=p['endY'],endX=p['startX'],endY=p['startY']),x):return False
 if ty=='fill'or ty=='pour':
  pt=p['points']
  if not x.get('source'):return False
  xy=polypts(x['source']);return Poly(xy).hausdorff_distance(Poly([(u*a,u*b) for a,b in pt]))<.0003
 return True
def find(curr,ty,p):
 return [x for x in curr['copper'][ty+'s'] if match(ty,p,x)]
def starts(pre,v):
 a=read(pre+'.json')
 verify_doc(a)
 assert a['semanticSha256']==v['semanticSha256']
 for k in ('lines','vias','fills','pours','regions','arcs'):
  assert {x['primitiveId'] for x in a['copper'][k]}=={x['primitiveId'] for x in v['copper'][k]},k
def issue(pre,tag,groups):
 b=make();nameset=set(groups.split(','))
 snap=read(pre+'.json');verify_doc(snap)
 gv=nameset&{o['group']for o in b.add}
 assert not b.check(verbose=0,only=gv)
 book=dict(version=1,meta=dict(name=tag,project=pr,doc=pcb),steps=[])
 steps=book['steps']
 def step(fn,p):steps.append(dict(id='s%04d'%(len(steps)+1),action=fn,payload=p))
 if 'rm' in nameset:
  lineids={q['primitiveId']:q for q in snap['copper']['lines']}
  assert all(lineids.get(k)==m for m in c['lines'] if (k:=m['primitiveId'])in b.removed)
  step('pcb.route.delete',dict(primitiveIds=b.removed,kind='track'))
 if 'tidy' in nameset:
  old=read('cross06.json')['copper']['lines']
  sel=[m for m in old if m['net']=='TOF_SPI4_CS' and m['primitiveId']!='db28d457fa99aab5']+[m for m in old if m['net']==aux][:7]
  assert len(sel)==10 and all(m in snap['copper']['lines'] and not m['locked']for m in sel)
  step('pcb.route.delete',dict(primitiveIds=[m['primitiveId']for m in sel],kind='track'))
 for o in b.add:
  if o['group'] not in nameset:continue
  if o['group']=='tidy'and o['n']=='TOF_SPI4_CS'and o['d'][0]==pos['J2.2']:continue
  a,p=render(o);assert not find(snap,o['ty'],p),(o['key'],'duplicate')
  step(a,p)
 for o in b.pours:
  if o['group']in nameset:
   assert not any(q['net']==o['n']and q['layer']==o['l']for q in snap['copper']['pours'])
   step(*pourp(o))
 assert steps
 print(tag,len(steps),Counter(s['action']for s in steps))
 save(tag+'.book.json',book);b.dump(tag+'.design.json')
def check(pre,tag,after=None):
 initial=read(pre+'.json');verify_doc(initial)
 curr=read((after or tag)+'.json');verify_doc(curr)
 book=read(tag+'.book.json')
 assert book['meta']['project']==pr and book['meta']['doc']==pcb
 old={o['primitiveId']:o for t in ('lines','vias','fills','pours')for o in initial['copper'][t]}
 new={o['primitiveId']:o for t in ('lines','vias','fills','pours')for o in curr['copper'][t]}
 expected=set(old)
 found={};errors=[]
 native=kind('VIA',read_export(tag+'.epro2')['docs'][pcb]['rows']) if Path(tag+'.epro2').exists()else{}
 for x in curr['copper']['vias']:
  if native:
   v1=native[x['primitiveId']]
   assert round(v1['viaDiameter'])==x['diameter'] and round(v1['holeDiameter'])==x['holeDiameter']
 def merge_lines(initial,curr,book):
  union=defaultdict(list);end=defaultdict(list);deleted={k for step in book['steps']if step['action']=='pcb.route.delete'for k in step['payload']['primitiveIds']}
  def add(t,hold):
   key=t['net'],t['layer'],round(t['lineWidth'],4)
   hold[key].append(LS(txy(t)))
  for m in initial['copper']['lines']:
   if m['primitiveId']not in deleted:add(m,union)
  for step in book['steps']:
   if step['action']=='pcb.line.create':add(step['payload'],union)
  for m in curr['copper']['lines']:add(m,end)
  assert set(union)==set(end)
  for k in union:
   x,y=sh.union_all(union[k]),sh.union_all(end[k])
   if not (x.buffer(.00002).covers(y)and y.buffer(.00002).covers(x)and abs(x.length-y.length)<.0002):
    print('junction shift mm',k,x.hausdorff_distance(y),x.length-y.length)
    assert x.buffer(.002).covers(y)and y.buffer(.002).covers(x)and abs(x.length-y.length)<.003,k
  return {m['primitiveId']for m in curr['copper']['lines']}

 for s in book['steps']:
  ty=s['action'].split('.')[1];p=s['payload']
  if ty=='route':
   expected-=set(p['primitiveIds']);continue
  ls=find(curr,ty,p)
  if ty=='via' and ls and native:
   vv=native[ls[0]['primitiveId']]
   assert abs(vv['viaDiameter']-p['diameter'])<.0003 and abs(vv['holeDiameter']-p['holeDiameter'])<.0003 and vv['netName']==p['net']
  if len(ls)!=1:
   errors.append((s['id'],ty,p['net'],len(ls)));continue
  uid=ls[0]['primitiveId'];assert uid not in expected;expected.add(uid);found[s['id']]=uid
 if errors and all(x[1]=='line'for x in errors) or (set(new)!=expected and all(k in {s['primitiveId']for w in (initial,curr)for s in w['copper']['lines']}for k in set(new)^expected)):
  ids=merge_lines(initial,curr,book)
  expected={k for k in expected if k not in {o['primitiveId']for o in initial['copper']['lines']}} | ids
  print('Geometric proof of merged segments by net, layer, width',len(errors))
  errors.clear()
 print(tag,'matched',len(found),'anomaly',len(errors),errors[:10],'other changes',len(set(new)^expected))
 save(tag+'.receipt.json',found)
 assert not errors and set(new)==expected
 for k in set(new)&set(old):
  if old[k]!=new[k] and 'priority'in old[k]:
   assert {z for z in old[k] if old[k][z]!=new[k][z]}=={'priority'}
   pl=Poly(polypts(old[k]['source']))
   for q in curr['copper']['pours']:
    if q['layer']==old[k]['layer']and q['primitiveId']!=k:assert pl.distance(Poly(polypts(q['source'])))>.3
   print('Disjoint pour renumbered',k,old[k]['priority'],new[k]['priority']);continue
  assert old[k]==new[k],k
 print('unchanged',len(set(new)&set(old)))
if __name__=='__main__':
 if sys.argv[1]=='issue':issue(*sys.argv[2:])
 if sys.argv[1]=='verify':check(*sys.argv[2:])
 if sys.argv[1]=='gate':starts(sys.argv[2],read(sys.argv[3]+'.json'));print('fresh')


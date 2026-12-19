from commit4 import *
remove={'J3','J4','J5'}
n76={r:d for r,d in n1.items()if r not in remove}
assert len(n76)==76
def check_source(fn):
 c=readc('bus',fn);k=read(fn)['result']['wires']
 assert len(c)==46 and len(k)==71 and nets('before-cut-net.json')[1]==n1
 assert read('sync-export.json')['result']['sha256']==hashlib.sha256(Path('sync.epro2').read_bytes()).hexdigest()
 full(parts('sync-parts.json'))
 assert all({m['pinNumber']:m['net']for m in q['pins']}==n1[q['designator']]and keepid(q['designator'])==q['uniqueId']for q in c if q['componentType']=='part')
 s=lambda ss:sorted((v['primitiveId'],v.get('designator'),v['x'],v['y'],v['net'],v['rotation'])for v in ss)
 assert s(c)==s(readc('bus','remove-pre-bus-list.json'))
 assert sorted(str(q)for q in k)==sorted(str(q)for q in read('remove-pre-bus-list.json')['result']['wires'])
 return c,k
def cutplan():
 c,k=check_source('remove-pre-bus-list.json')
 w={q['primitiveId']:q['rawLine'] for q in k if q['y0']<480}
 assert len(w)==15 and all(min(v[1::2])>=255 and max(v[1::2])<=430 for v in w.values())
 obsolete=[v for v in c if v.get('designator')in remove or (v['componentType']=='netflag'and v['x']in (370,555)and v['y']in (405,265))]
 assert len(obsolete)==7
 goneid=set(w)|{q['primitiveId']for q in obsolete}
 moves=[];wire=[]
 byxy={(q['x'],q['y']):q for q in c if q['y']<480 and q['componentType']!='sheet' and q not in obsolete}
 def move(fx,fy,x,y,nm):
  q=byxy.pop((fx,fy));assert (q.get('designator')or q['net'])==nm
  if (fx,fy)!=(x,y):moves.append((q['primitiveId'],x,y))
 move(120,330,120,330,'C2');move(180,405,120,405,net);move(180,265,120,255,'GND')
 wire.extend([[[120,350],[120,405]],[[120,310],[120,255]]])
 old=[
  ('U9',(875,305),(835,315),(760,330),(830,270)),
  ('U2',(875,415),(835,425),(760,425),(830,380)),
  ('U3',(985,305),(920,365),(925,320),(940,270))]
 for x,(r,ic,t,po,gd) in zip([465,735,1005],old):
  move(*ic,x,330,r);move(*t,x-45,340,'DATA');move(*po,x-140,390,net);move(*gd,x-65,270,'GND')
  wire.extend([[[x-20,340],[x-45,340]],[[x-20,330],[x-140,330],[x-140,390]],[[x-20,320],[x-65,320],[x-65,270]]])
 assert not byxy and len(moves)==13
 for i,v in enumerate(wire):
  assert all(sh.LineString(v).distance(sh.LineString(z))>9.99 for z in wire[:i])
  assert all(x%5==y%5==0 for x,y in v)
 st=[dict(id='removeOld',action='schematic.primitives.delete',payload=dict(primitiveIds=sorted(goneid)))]
 st.extend(dict(id='move'+str(i),action='schematic.component.modify',payload=dict(primitiveId=t,patch=dict(x=x,y=y))) for i,(t,x,y)in enumerate(moves))
 st.extend(dict(id='wire'+str(i),action='schematic.wire.create',payload=dict(points=v)) for i,v in enumerate(wire))
 save('nosolder.json',dict(version=1,meta=dict(name='clean_harness',project=p,doc=pages['bus']),steps=st))
 frame=read(r2/'build/frame-bus.json');frame['documentId']=pages['bus'];frame['frames']=frame['frames'][1:]
 for f,(x1,x2,title)in zip(frame['frames'],[(40,225,'7.4 V   母线滤波'),(245,1090,'共用 7.4 V     U9 左腿     U2 右腿     U3 头颈          1 DATA     2 +7.4 V     3 GND          每座单舵机，禁止串供')]):
  f.update(title=title,titleX=x1+20,titleY=461,fontSize=14,color='#235775',rect=dict(minX=x1,minY=215,maxX=x2,maxY=480))
 save('frame-76.json',frame)
 print('preflight',len(w),'old trees',len(moves),'symbol shifts',len(wire),'fresh schematic wires')
def verify76(fn):
 raw,d=nets(fn)
 assert d==n76,(set(d)^set(n76),[(r,d[r],n76[r])for r in d if r in n76 and d[r]!=n76[r]][:6])
 assert sum(map(len,d.values()))==239
 for r,v in raw.items():
  pr=v['props'];ref=bom[r]
  for k in ['Unique ID','Supplier Part','Manufacturer Part','Value','FootprintName','Add into BOM','Convert to PCB']:
   assert pr.get(k)==ref.get(k),(r,k,pr.get(k),ref.get(k))
 print('official',len(d),'components,',sum(map(len,d.values())),'logical pins; rail',sorted(r+'.'+m for r,t in d.items() for m,z in t.items() if z==net))
 save('expected-76.json',d)
def vbus(fn):
 t=readc('bus',fn);prior={q['primitiveId']:q for q in readc('bus','remove-pre-bus-list.json')}
 assert len(t)==39
 for x in t:
  old=prior[x['primitiveId']]
  for k in ['componentType','designator','net','rotation','mirror','addIntoPcb','addIntoBom','supplierId','manufacturerId','uniqueId']:
   assert x.get(k)==old.get(k),(k,x['primitiveId'])
  if old['y']>490:assert x['x']==old['x']and x['y']==old['y']
  if x['componentType']=='part':assert {m['pinNumber']:m['net']for m in x['pins']}==n76[x['designator']]
 print('schematic symbols unchanged except specified three deletions and four redundant rail markers')
def cutpcb():
 t=parts('sync-parts.json');full(t)
 assert not fixed&remove
 assert read('expected-76.json')==n76
 assert all(not t[r]['locked']and not t[r]['addIntoBom']and pins(t[r])=={'1':net,'2':'GND'} for r in remove)
 book('del3',[dict(id='removeLands',action='pcb.component.delete',payload=dict(primitiveIds=[t[r]['primitiveId']for r in sorted(remove)]))]);usebase('del3','sync-parts.json')
def pcb76(t,placed=False):
 assert set(t)==set(n76)
 fixed_ok(t)
 src=parts('sync-parts.json')
 for r,c in t.items():
  assert only_nets(c,n76[r]),r
  assert uid(c)==keepid(r) and c['primitiveId']==src[r]['primitiveId'],r
  for k in ['name','manufacturerId','supplierId','addIntoBom','locked']:assert c.get(k)==src[r].get(k),(r,k)
  if not placed:assert row(c)==row(src[r]) and exact_pad(c)==exact_pad(src[r])
 assert sum(len(c['pads']) for c in t.values())==245
 print('76 linked, 245 physical pads, 20 fixed parts identical. All 3 WIRE lands absent.')
if __name__=='__main__':cutplan()



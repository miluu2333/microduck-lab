"""Incremental SCH to PCB reconciliation using named typed easyeda commands. No import dialog or route writes."""
from verify_sch import *
from copy import deepcopy
import hashlib,math
sys.path.insert(0,str(r2/'交付/核对数据'))
from scope_compare import read_export
uid=lambda c:c.get('uniqueId')
def parts(filename):
 d=read(filename)
 assert d['ok'] and d['context']['projectUuid']==p and d['context']['documentUuid']==pcb and d['context']['documentType']=='pcb'
 rows=d['result']['components'];v={q['designator']:q for q in rows}
 assert len(v)==len(rows)==len(set(uid(t)for t in rows))==len({q['primitiveId']for q in rows}) and all(uid(t)for t in rows),'invalid bindings'
 return v
def eq(a,b,eps=.001):return abs(a-b)<=eps
def ang(x):return round(x)%360
def row(c):return (c['x'],c['y'],ang(c['rotation']),c['layer'])
def padgeo(c):
 def shape(m):return (m['padNumber'],m['layer'],round(m['x']-c['x'],3),round(m['y']-c['y'],3),round(m.get('width',0),3),round(m.get('height',0),3),m['shape'][0])
 return sorted(map(shape,c['pads']))
def nearpad(x,y):
 def key(v):
  return v[0],v[1],v[6],round(v[2],1),round(v[3],1),round(v[4],1),round(v[5],1)
 a1=sorted(padgeo(x),key=key);b1=sorted(padgeo(y),key=key)
 return len(a1)==len(b1)and all(s[:2]==t[:2] and s[6]==t[6]and all(eq(s[i],t[i],.101)for i in range(2,6))for s,t in zip(a1,b1))
def net_key(c):return collections.Counter((m['padNumber'],m['net']) for m in c['pads'])
def only_nets(c,n):
 return set(pins(c))==set(n)and all(n[m['padNumber']]==m['net']for m in c['pads'])
def norm_copper(board):
 b=deepcopy(board['copper'])
 def lines(c):
  return sorted([(t['primitiveId'],t['lineWidth'],t['layer'],t['locked'],t['net'],sorted((round(t[k+'X'],4),round(t[k+'Y'],4))for k in ('start','end')))for t in c])
 b['lines']=lines(b['lines'])
 return b
def no_copper_change(s):
 assert s['project']==D['project']==p and s['outline']==D['outline'] and s['copperLayers']==D['copperLayers']==4
 assert norm_copper(s)==norm_copper(D)and s['rules']==D['rules']
 return True
bom=read('native-bom.json')
changed=sorted(r for r in n1 if r not in added and n1[r]!=n0[r])
assert set(changed)==set('U9 U2 U3 U4 U5 J3 J4 J5 C2 R27 R28'.split())
def keepid(r):return bom[r]['Unique ID']
stages={r:r[0]+str(800+int(r[1:]))for r in changed}
station={r:(3300+750*(i%3),500+760*(i//3))for i,r in enumerate([*added,*changed])}
def guard_base(state):
 assert set(state)==set(a)
 for r,v in a.items():
  assert state[r]['primitiveId']==v['primitiveId'] and uid(v)==uid(state[r]) and row(state[r])==row(v)and state[r]['locked']==v['locked'] and nearpad(state[r],v) and net_key(state[r])==net_key(v),r
def proof():
 # Guard specifically against stale reads, double import, same-name errors and false positives.
 d=read('rec-reload.json')
 assert d['saved']and d['reloaded']==pcb
 for fn in ['rec-parts.json','laterparts.json','currentparts.json']:
  guard_base(parts(fn))
 assert read('rec-parts.json')['createdAt']>read('laterparts.json')['createdAt']
 no_copper_change(read('presync.json'))
 assert read('expected-79.json')==n1
 initial=read_export('before.epro2')['docs']
 archived=read_export('check-import.epro2')['docs']
 assert archived[pcb]['sha256']==initial[pcb]['sha256']
 assert archived[pages['c']]['deleted']
 assert all(archived[pages[k]]['meta']['title']==newname[k]for k in ('a','b'))
 assert read('mid-import.json')['result']['sha256']==hashlib.sha256(Path('check-import.epro2').read_bytes()).hexdigest()
 assert set(added)==set(n1)-set(n0)and set(n0)-set(n1)==gone
 assert all(a[r]['uniqueId']==keepid(r)for r in set(n0)&set(n1))
 assert set(stages.values()).isdisjoint(n0) and set(stages.values()).isdisjoint(n1)
 assert not gone&fixed and not fixed&set(added) and fixed&set(changed)=={'U2','U3','U9'}
 for fn in ['polar-view.json','b-short.json']:
  listed=read(fn)['result']['components']
  assert len(set(q.get('designator') for q in listed)&set(added))==2
  for q in listed:
   r=q.get('designator')
   if r in added:
    assert q['uniqueId']==keepid(r) and {m['number']:m['net'] for m in q['pins']}==n1[r]
 print('Verified source and backup. Only 4 new, 17 retired, 11 bus owners; entire copper and all physical endpoints guarded.')
def device(r):
 if r in added:
  q=read('localcap.json')['result']['components'][0]
  assert q['lcsc']==bom[r]['Supplier Part']=='C48970398'
 elif r in ('J3','J4','J5'):
  q=read(r2/'build/find-confirm.json')['result']['components'][0]
  assert q['libraryUuid']==p and q['uuid']==bom[r]['Device'] and q['manufacturerId']==bom[r]['Manufacturer Part']
 else:
  q=next(c[r]for c in (groupby(k) for k in ['a','b','bus'])if r in c)
  assert q['supplierId']==bom[r]['Supplier Part'] and q['footprint']['uuid']==bom[r]['Footprint'] and q['primitiveId']
  q=q['device'];assert len(q['uuid'])==32
 return {'libraryUuid':q['libraryUuid'],'uuid':q['uuid']}
def staged_id(r):return 'ez4st'+r if r in stages else keepid(r)
def add_step(r):
 assert r in station
 x,y=station[r]
 layer=a[added.get(r,r)]['layer']
 ang0=ang(a[added.get(r,r)]['rotation'])
 if r in added:ang0=0; layer=1 if r in ['C40','C41']else 2
 return dict(id='stage'+r,action='pcb.add_component',payload=dict(**device(r),designator=stages.get(r,r), uniqueId=staged_id(r),x=x,y=y,layer=layer,rotation=ang0,nets=n1[r]))
def book(name,steps):
 assert steps and len(set(q['id']for q in steps))==len(steps)
 save(name+'.json',dict(version=1,meta=dict(name=name,project=p,doc=pcb),steps=steps))
def verify_add(state,r,body=True):
 t=state[stages.get(r,r)]
 assert uid(t)==staged_id(r)and only_nets(t,n1[r]),r
 src=a[added.get(r,r)]
 assert len(t['pads'])==len(src['pads']),r
 if body and r in changed:
  assert nearpad(t,src),(r,padgeo(t)[:3],padgeo(src)[:3])
 return True
def inspect(filename):
 t=parts(filename)
 print(len(t),'objects, new',sorted(set(t)-set(a)),'removed',sorted(set(a)-set(t)))
 print('original objects changed',sorted(r for r in set(t)&set(a) if t[r]!=a[r]))
 for r in station:
  if stages.get(r,r) in t:
   k=t[stages.get(r,r)]
   print(r,k['designator'],uid(k),row(k),only_nets(k,n1[r]),nearpad(k,a[added.get(r,r)]),k['manufacturerId'],k.get('supplierId',''),k['addIntoBom'],k['name'])
def test():
 proof()
 guard_base(a)
 for bad in ['net','move','uid','duplicate','deleted']:
  t=deepcopy(a)
  if bad=='net':t['U9']['pads'][0]['net']='bad'
  if bad=='move':t['J1']['x']+=.001
  if bad=='uid':t['J3']['uniqueId']='stale'
  if bad=='duplicate':t['Q888']=deepcopy(t['J3'])
  if bad=='deleted':del t['C30']
  try:guard_base(t)
  except AssertionError:continue
  raise ValueError('stale state accepted: '+bad)
 for r in station:
  z=add_step(r)
  assert z['payload']['x']*.0254>board.bounds[2]+10
 print('negative tests passed, device identity and pin maps ready')
if __name__=='__main__':
 if len(sys.argv)>1:inspect(sys.argv[1])
 else:
  test()
  book('add-in', [add_step(r)for r in added])
  book('add-sample',[add_step(r)for r in ['J3','U9','U4','C2','R27']])
  book('add-match',[add_step(r)for r in ['J4','J5','U2','U3','U5','R28']])




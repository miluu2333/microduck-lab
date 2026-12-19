from check_delta import *
import hashlib,zipfile
def usebase(key,fn):
 f='commit-baselines.json';d=read(f)if Path(f).exists()else {}
 d[key]=fn;save(f,d)
def mod(c,id,**patch):return dict(id=id,action='pcb.component.modify',payload=dict(primitiveId=c['primitiveId'],patch=patch))
def exact_pad(c):
 return sorted((m['padNumber'],m['layer'],round(m['x'],5),round(m['y'],5),ang(m['rotation']),round(m.get('width',0),4),round(m.get('height',0),4),str(m['shape']))for m in c['pads'])
def fixed_ok(t,staged=False):
 for r in fixed:
  c=t[stages.get(r,r) if staged else r]
  assert row(c)==row(a[r]) and exact_pad(c)==exact_pad(a[r]) and all(eq(c['bbox'][k],a[r]['bbox'][k],.00001) for k in keys),(r,row(c),row(a[r]),exact_pad(c),exact_pad(a[r]))
  if r not in changed:assert c['primitiveId']==a[r]['primitiveId']
def require(t):
 assert len(stage_check(t))==15
 for r in station:
  verify_add(t,r)
  c=t[stages.get(r,r)];src=a[added.get(r,r)]
  assert c['manufacturerId']==src['manufacturerId'] and c.get('supplierId','')==src.get('supplierId','') and c['addIntoBom']==src['addIntoBom'] and not c['locked']
  if r in stages:assert all(eq((c['bbox'][k]-c[k[-1].lower()]),(src['bbox'][k]-src[k[-1].lower()]),.00001) for k in keys)
def prepare():
 fn='end-add-match.json';t=parts(fn);require(t)
 steps=[]
 for r in ['J3','J4','J5']:
  steps.append(mod(t[stages[r]],'mark'+r,name=a[r]['name']))
 for r in ['U9','U2','U3']:
  steps.append(mod(t[stages[r]],'exact'+r,x=a[r]['x'],y=a[r]['y']))
 book('verify-anchors',steps);usebase('verify-anchors',fn)
def approve(fn,dump):
 proof()
 t=parts(fn);require(t);fixed_ok(t,True)
 d=read(dump);no_copper_change(d)
 assert set(x['primitiveId'] for x in d['components'])==set(c['primitiveId']for c in t.values())
 for r in changed:
  assert t[stages[r]]['name']==a[r]['name'],r
 print('Physical pin arrays & bboxes match at all twenty fixed sites. All 75 tracks, one via, keepouts & screw holes retained.')
 assert all(not a[r]['locked'] for r in gone|set(changed))
 steps=[]
 # Retire only verified older PCB records. New three sockets already have the exact physical pad centers.
 old=[t[r]['primitiveId'] for r in sorted(gone|set(changed))]
 assert len(old)==28
 assert all(t[k]['primitiveId']not in old for k in set(stages.values())|set(added))
 steps.append(dict(id='retire',action='pcb.component.delete',payload=dict(primitiveIds=old)))
 for r in ['U9','U2','U3','J3','J4','J5','U4','U5','R27','R28','C2']:
  q=t[stages[r]];pt=dict(designator=r,uniqueId=keepid(r))
  if r not in fixed:pt.update(x=a[r]['x'],y=a[r]['y'])
  steps.append(mod(q,'bind'+r,**pt))
 book('reconcile',steps);usebase('reconcile',fn)
def full(t,unchanged=True):
 assert set(t)==set(n1),set(t)^set(n1)
 fixed_ok(t)
 for r,c in t.items():
  assert uid(c)==keepid(r)and only_nets(c,n1[r]),(r,uid(c),keepid(r),pins(c),n1[r])
  src=a[added.get(r,r)]
  if r in a and r not in changed:assert c['primitiveId']==src['primitiveId']
  if r in a and unchanged:assert row(c)==row(src) and nearpad(c,src),r
  assert c.get('supplierId','')==src.get('supplierId','')and c['manufacturerId']==src['manufacturerId']and c['addIntoBom']==src['addIntoBom'] and c['name']==src['name'],r
 print('PCB binding, physical endpoints and all schematic net names verified:',len(t),sum(len(q['pads'])for q in t.values()),'pads')
if __name__=='__main__':
 if len(sys.argv)==1:prepare()
 elif sys.argv[1]=='ready':approve(sys.argv[2],sys.argv[3])
 elif sys.argv[1]=='full':full(parts(sys.argv[2]))

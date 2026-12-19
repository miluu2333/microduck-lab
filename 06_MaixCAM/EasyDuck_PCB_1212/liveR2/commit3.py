from stage3 import *
def finalcheck(fn):
 a=pcs(fn);print('count',len(a),set(props)-set(a),set(a)-set(props));assert len(a)==89 and set(a)==set(props)
 for r,m in a.items():check(r,m)
 print('verified',sum(len(m['pads']) for m in a.values()),'pads');print('J2',[(p['padNumber'],p['x'],p['y']) for p in a['J2']['pads']][:3]);print('max movement',max(abs(p[t]-q[t])for r in ['J1','J2'] for p in a[r]['pads'] for q in A[r]['pads'] if p['padNumber']==q['padNumber'] for t in ('x','y')))
if __name__=='__main__':
 a=validate('stage-stored');assert all(a[r]['primitiveId']==A[r]['primitiveId'] for r in obsolete);assert not b['copper']['lines'] and not b['copper']['vias'];steps=[('pcb.component.delete',dict(primitiveIds=[a[r]['primitiveId'] for r in obsolete]))]
 for r in new:
  if temp(r)==r:continue
  q=dict(designator=r)
  if uid(r)!=props[r]['Unique ID']:q['uniqueId']=props[r]['Unique ID']
  if r=='J2':q.update({k:A['J2'][k] for k in ('x','y','rotation')})
  steps.append(modify(a[temp(r)],**q))
 book('commit3',steps)

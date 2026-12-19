from sync3 import *
import csv
A=pcs('test1-stored'); targetUid={v['Unique ID']for v in props.values()};assert len(targetUid)==89
new=[r for r in need if r!='CN16'];obsolete=[r for r,m in A.items()if m['uniqueId']not in targetUid or r in new];assert len(obsolete)==26
coords={row[0]:row[6:] for row in list(csv.reader(open('../R2_双开关/R2_位号核对与布局.csv',encoding='utf-8-sig')))[1:] if row[6]};coords['CN16']=['B','11.7','39.4','180']
def temp(r):return 'Z'+str(901+new.index(r)) if r in new and r in A else r
def uid(r):return 'R3TEMP'+str(new.index(r)) if props[r]['Unique ID'] in old else props[r]['Unique ID']
def modify(m,**patch):return ('pcb.component.modify',dict(primitiveId=m['primitiveId'],patch=patch))
def staging():
 steps=[]
 for i,r in enumerate(new):
  x,y=3450+(i%9)*1000,3100+(i//9)*900
  l=1 if coords[r][0]=='T' else 2
  steps.append(add(r,x,y,l,0,temp(r),uid(r)))
 assert len({q['designator']for k,q in steps})==len(new);book('stage3',steps)
def validate(d):
 a=pcs(d);print(len(a),'parts');errs=[]
 for r in new:
  m=a.get(temp(r));q=props[r]
  if not m:errs.append((r,'missing'));continue
  pins={p['padNumber']:p.get('net','') for p in m['pads']}
  if m['uniqueId']!=uid(r) or m['supplierId']!=q['Supplier Part'] or m['manufacturerId']!=q['Manufacturer Part'] or N[r]!=pins:errs.append((r,m['uniqueId'],m['supplierId'],pins,N[r]))
 print('errors',len(errs),errs[:4]);assert not errs and len(a)==115
 for r,c in A.items():assert c['primitiveId']==a[r]['primitiveId'] and c['uniqueId']==a[r]['uniqueId'] and not c['locked']
 return a
if __name__=='__main__':staging();print(new,obsolete)


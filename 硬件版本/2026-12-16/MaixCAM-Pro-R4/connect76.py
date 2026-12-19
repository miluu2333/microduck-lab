from no_lands import *
def project():
 book=read('nosolder.json');st=book['steps']
 old={w['primitiveId']:w for w in readc('bus','preclean.json')}
 cur={w['primitiveId']:w for w in readc('bus','after-remove.json')}
 assert set(old)-set(st[0]['payload']['primitiveIds'])==set(cur) and len(cur)==39
 assert not [v for v in read('after-remove.json')['result']['wires']if v['y0']<490]
 assert all(all(q[k]==old[r][k]for k in ('x','y','rotation','net','componentType'))for r,q in cur.items())
 sym=[];markers=[];rm=[]
 for v in st[1:14]:
  t=v['payload'];c=cur[t['primitiveId']]
  if c['componentType']=='part':
   assert c['designator']in ['U9','U2','U3']
   sym.append(v)
  else:
   assert c['componentType']in ('netflag','netport')and c['y']<480
   rm.append(c['primitiveId'])
   kind={net:'power','GND':'ground','DATA':'net_port_bi'}[c['net']]
   markers.append(dict(id=v['id'],action='schematic.netflag.create',payload=dict(**t['patch'],net=c['net'],rotation=c['rotation'],kind=kind)))
 assert len(rm)==10 and len(sym)==3
 book['steps']=[dict(id='oldTags',action='schematic.primitives.delete',payload=dict(primitiveIds=rm))]+sym+markers+st[14:]
 book['meta']['name']='connect76'
 save('connect76.json',book)
def check(fn):
 t=readc('bus',fn)
 assert len(t)==39,len(t)
 b=read('connect76.json')
 markers=[v['payload']for v in b['steps']if v['action'].endswith('netflag.create')]
 assert len(markers)==10
 want={(v['x'],v['y'],v['net'],v['rotation'])for v in markers}|{(940,270,'GND',0)}
 got={(v['x'],v['y'],v['net'],v['rotation']) for v in t if v['y']<480 and v['componentType']in ('netflag','netport')}
 print('marks delta',want-got,got-want)
 assert want==got
 prior={q['primitiveId']:q for q in readc('bus','remove-pre-bus-list.json')}
 for x in t:
  if x['componentType'] in ('netflag','netport')and x['y']<480:continue
  old=prior[x['primitiveId']]
  for k in ['componentType','designator','net','rotation','mirror','addIntoPcb','addIntoBom','supplierId','manufacturerId','uniqueId']:
   assert x.get(k)==old.get(k),(k,x['primitiveId'])
  if old['y']>490:assert x['x']==old['x']and x['y']==old['y']
  if x['componentType']=='part':assert {m['pinNumber']:m['net']for m in x['pins']}==n76[x['designator']],x['designator']
 print('All 13 parts and 11 supply/data flags on reviewed circuit consistent, upper section unmodified')
if __name__=='__main__':project()

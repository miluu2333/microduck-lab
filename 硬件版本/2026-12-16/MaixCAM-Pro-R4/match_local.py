from no_lands import *
rebind=['C2','U9','U2','U3']
tag={r:r[0]+str(990+int(r[1:]))for r in rebind}
refparts=parts('placed-parts.json')
def devmap(q):
 arr=read('lib-'+q+'.json')['result']['components']
 target='U9' if q=='292253-3'else 'C2'
 v=next(i for i in arr if i['uuid']==bom[target]['Device'])
 assert v['libraryUuid']==p and v['lcsc']==bom[target]['Supplier Part'] and v['manufacturerId']==bom[target]['Manufacturer Part'] and v['footprintName']==bom[target]['FootprintName']
 return v
def locallink(name,skip=False):
 docs=read_export(name+'.epro2')['docs'];d=docs[pcb]['rows'];t=parts(name+'-parts.json')
 attrs=collections.defaultdict(dict)
 for k,v in d.items():
  if json.loads(k)[0]=='ATTR':attrs[v['parentId']][v['key']]=v['value']
 mismatches=[]
 for r,c in t.items():
  s=next((q for q,x in tag.items()if x==r),r)
  values=attrs[c['primitiveId']]
  if any(values.get(k)!=bom[s][k]for k in ('Device','Footprint')):mismatches.append(r)
 print('local device/footprint mismatch',mismatches)
 if not skip:assert not mismatches
 return mismatches
def create():
 pcb76(refparts,True)
 assert set(locallink('placed',True))==set(rebind)
 assert read('placed-export.json')['result']['sha256']==hashlib.sha256(Path('placed.epro2').read_bytes()).hexdigest()
 steps=[]
 for i,r in enumerate(rebind):
  mpn=bom[r]['Manufacturer Part']
  dev=devmap(mpn)
  c=refparts[r];assert not c['locked']
  q=dict(libraryUuid=p,uuid=dev['uuid'],designator=tag[r],uniqueId='lib4'+r,x=c['x']+2800,y=c['y'],layer=c['layer'],rotation=ang(c['rotation']),nets=n76[r])
  steps.append(dict(id='align'+r,action='pcb.add_component',payload=q))
 book('exact-local',steps);usebase('exact-local','placed-parts.json')
def approve(fn):
 t=parts(fn+'-parts.json')
 assert set(locallink(fn,True))==set(rebind)
 assert no_copper_change(read(fn+'.json'))
 assert set(t)==set(refparts)|set(tag.values())
 assert sig({r:t[r]for r in refparts})==sig(refparts)
 for r in rebind:
  c=t[tag[r]];src=t[r]
  assert c['uniqueId']=='lib4'+r and c['manufacturerId']==src['manufacturerId'] and c['supplierId']==src['supplierId'] and c['name']==src['name'] and c['addIntoBom']==src['addIntoBom'],(r,c['name'],src['name'])
  assert padgeo(c)==padgeo(src)and only_nets(c,n76[r]),(r,padgeo(c),padgeo(src))
  assert all(eq(c['bbox'][k]-(2800 if k[-1]=='X'else 0),src['bbox'][k],.00001)for k in keys),r
 steps=[dict(id='retireAliases',action='pcb.component.delete',payload=dict(primitiveIds=[t[r]['primitiveId']for r in rebind]))]
 for r in rebind:
  c=t[r];steps.append(mod(t[tag[r]],'restore'+r,designator=r,uniqueId=keepid(r),x=c['x'],y=c['y']))
 book('bind-local',steps);usebase('bind-local',fn+'-parts.json')
def finalid(fn):
 locallink(fn);t=parts(fn+'-parts.json')
 assert set(t)==set(n76);fixed_ok(t)
 for r,c in t.items():
  src=refparts[r]
  if r not in rebind:assert src['primitiveId']==c['primitiveId'],r
  assert uid(c)==keepid(r) and only_nets(c,n76[r]) and all(src.get(k)==c.get(k)for k in ('name','supplierId','manufacturerId','locked','addIntoBom')),r
  assert row(c)==row(src) and exact_pad(c)==exact_pad(src),(r,exact_pad(c),exact_pad(src))
 assert no_copper_change(read(fn+'.json'))
 print('all 76 components, 245 pads and original library refs agree.')
if __name__=='__main__':create()

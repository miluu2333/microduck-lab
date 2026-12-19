from direct7 import *
orig=nlist('directB-net.json')
catalog={v['lcsc']:v for f in here.glob('pot8-*.json')for v in read(f)['result']['components']if v.get('lcsc')}
def refs(p):
 n=int(p=='b')
 return {f'RP{1+n}':'C55071',f'R{9+3*n}':'C852952',f'R{10+3*n}':'C852545'}
def plangen(p):
 s=p.upper();tag='trim8'+s;z=items('direct'+s,p);pl=book(p,tag)
 for r,num in refs(p).items():
  c=z[r];v=catalog[num]
  assert c['footprint']['name']==v['footprintName'] and c['uniqueId']==orig[r]['props']['Unique ID']
  push(pl,'component.replace',primitiveId=c['primitiveId'],deviceUuid=v['uuid'],deviceLibraryUuid=v['libraryUuid'])
 save(tag+'.book.json',pl)
def orient(p):
 s=p.upper();tag='align8'+s;pl=book(p,tag);o=items('direct'+s,p);z=items('trim8'+s,p)
 assert set(o)==set(z) and wires(p,'direct'+s)==wires(p,'trim8'+s)
 for r,num in refs(p).items():
  c=z[r];v=catalog[num];a=o[r];print(r,c['supplierId'],xy(c),c['rotation'])
  assert c['supplierId']==num and c['manufacturerId']==v['manufacturerId']and c['otherProperty']['Value']==v['value']and c['footprint']['name']==v['footprintName']and c['uniqueId']==a['uniqueId']
  if xy(c)!=xy(a):
   assert not r.startswith('RP') and c['rotation']==270 and a['rotation']==90
   push(pl,'component.modify',primitiveId=c['primitiveId'],preserveInstance=True,patch=dict(rotation=90,x=a['x'],y=a['y']))
 if pl['steps']:save(tag+'.book.json',pl)
def check8(p):
 s=p.upper();tag='align8'+s;t=nlist(tag+'-net.json');old=items('direct'+s,p);z=items(tag,p)
 assert pd(t)==pd(orig)and wires(p,'direct'+s)==wires(p,tag)
 target=refs('a') if p=='a'else refs('a')|refs('b')
 for r in t:
  v=t[r]['props'];d=orig[r]['props']
  assert v['Unique ID']==d['Unique ID']
  if r in target:
   a=catalog[target[r]];assert v['Manufacturer Part']==a['manufacturerId'] and v['Value']==a['value']and v['Supplier Part']==a['lcsc']
  else:assert v==d,r
 for r,c in z.items():
  assert xy(c)==xy(old[r]) and c['footprint']['name']==old[r]['footprint']['name']
 def get(k):return read(f'{tag}-{p}-{k}.json')
 print(get('read')['result']['check']['summary'],get('drc')['result']['summary'])
 assert get('read')['result']['check']['summary']['total']==0 and get('bridge-check')['result']['passed']and get('layout-lint')['ok'] and get('drc')['result']['passed']
if __name__=='__main__':globals()[sys.argv[1]](sys.argv[2])

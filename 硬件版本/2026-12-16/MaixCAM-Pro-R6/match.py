from edit6 import *
parts={v['lcsc']:v for f in here.glob('pick-*.json')for v in read(f)['result']['components']if v.get('lcsc')}
def spec(num):
 if num in lib:return lib[num]
 v=parts[num]
 return dict(deviceUuid=v['uuid'],deviceLibraryUuid=v['libraryUuid'],number=num,mpn=v['manufacturerId'],footprint=v['footprintName'],val=v['value'])
new={}
for p,n in [('a',0),('b',1)]:
 new[p]={**changes[p],f'R{9+n*3}':'C852472',f'R{10+n*3}':'C4219672',f'RP{1+n}':'C48484',f'C{11+n*10}':'C14860',f'C{12+n*10}':'C14860',f'C{15+n*10}':'C23630'}
 gone[p]+= [f'R{21+n*2}',f'R{22+n*2}']
def prep(p,prior,tag):
 pl=book(p,tag);z=items(prior,p);d=cp(prior,p)['result']
 assert wires(p)==wires(p,prior)
 names=['fb86cda10de6f3c1','058bab73f4f50680','fb8a183487ab5e51','8d60879c187d5a44','562f6936abbbd10b','965c342034a2f290','a1ad260c12be027f','e1fe414e5c6a777e','ed6836c2a275f3da','c11a4524940cc4df','feefdeef38759d82']
 ws=[k for k,v in wires(p).items() if v in [wires('a')[i]for i in names]or k=='ff47773ba19f4158']
 flags=[c['primitiveId']for c in d['components'] if c['componentType']=='netflag'and(c['x'],c['y'])in [(890,515),(905,485),(905,495),(1020,235)]]
 assert len(ws)==11 and len(flags)==3
 push(pl,'primitives.delete',primitiveIds=ws+flags+[z[r]['primitiveId'] for r in gone[p]])
 for r,num in new[p].items():
  v=spec(num);c=z[r]
  if c['supplierId']==num:continue
  assert c['uniqueId']==before[r]['props']['Unique ID']
  push(pl,'component.replace',primitiveId=c['primitiveId'],deviceUuid=v['deviceUuid'],deviceLibraryUuid=v['deviceLibraryUuid'])
 save(tag+'.book.json',pl)
if __name__=='__main__':prep(*sys.argv[1:])

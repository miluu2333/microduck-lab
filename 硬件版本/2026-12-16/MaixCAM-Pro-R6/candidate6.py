from base6 import *
def symdata(num):
 z=zipfile.ZipFile('sym-'+num+'.elibz2')
 assert sha('sym-'+num+'.elibz2')==read('symex-'+num+'.json')['result']['artifactSha256']
 lines=[s for s in z.namelist() if s.endswith('.elibu')]
 assert len(lines)==1
 records=[]
 for li in z.read(lines[0]).decode('utf-8').strip().splitlines():
  h,b=li.rstrip('|').split('||',1)
  records.append((json.loads(h),json.loads(b)))
 dev=read('dev-'+num+'.json')['result']['device']
 sym=read('sym-'+num+'.json')['result']['symbol']
 fp=read('foot-'+num+'.json')['result']['footprint']
 assert len(sym['subPartNames'])==1 and dev['association']['symbolUuid']==sym['uuid']==records[0][1]['uuid']
 assert dev['association']['footprintUuid']==fp['uuid']
 assert dev['property']['supplierId']==num
 props=dev['property']['otherProperty']
 attrs=defaultdict(dict)
 for h,b in records:
  if h['type']=='ATTR':attrs[b['parentId']][b['key']]=b.get('value')
 pin={}
 for h,b in records:
  if h['type']!='PIN':continue
  a=attrs[h['id']];num0=a['Pin Number']
  assert num0 not in pin
  pin[num0]=[b['x'],-b['y'],(180-b['rotation'])%360]
 return dict(deviceUuid=dev['uuid'],deviceLibraryUuid=dev['libraryUuid'],symbol=sym['uuid'],name=dev['name'],manufacturer=dev['property']['manufacturer'],mpn=dev['property']['manufacturerId'],number=num,footprint=fp['name'],footprintUuid=fp['uuid'],val=props.get('Value'),description=dev['description'],model=props.get('3D Model Title'),pins=pin,variant=sym['subPartNames'][0])
def wires(p,base='base'):
 q=read(base+'-'+p+'-list.json')['result']
 return {v['primitiveId']:v['rawLine']for v in q['wires']}
if __name__=='__main__':
 selection={}
 for f in sorted(here.glob('sym-C*.elibz2')):
  z=symdata(f.stem.split('-')[1]);selection[z['number']]=z
  print(z['number'],z['footprint'],z['val'],z['pins'])
 save('selection6.json',selection)
 for k in 'ab':
  w=wires(k);print(k,len(w)); print(*[(h,pts)for h,pts in w.items()if any(x in (60,165)for x in pts[::2])or (k=='a'and any(x in (120,1005,1020)for x in pts[::2]))],sep='\n')


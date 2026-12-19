from trim8 import *
p='usb';target=['U7','SW1'];dev=symdata('C431548')
old=items('pre9',p);net0=nlist('pre9-net.json')
def start():
 a=archive('prior9');b=archive('done8');assert a[pages[p]]['sha256']==b[pages[p]]['sha256']
 assert pd(net0)==pd(nlist('align8B-net.json'))
 pl=book(p,'small9')
 for r in target:
  c=old[r];assert c['supplierId']=='C2884789' and c['uniqueId']==net0[r]['props']['Unique ID']
  push(pl,'component.replace',primitiveId=c['primitiveId'],deviceUuid=dev['deviceUuid'],deviceLibraryUuid=dev['deviceLibraryUuid'])
 save('small9.book.json',pl)
def orient9(tag='small9',out='set9'):
 z=items(tag,p);assert set(z)==set(old)and wires(p,tag)==wires(p,'pre9')
 pl=book(p,out)
 for r in target:
  a=old[r];c=z[r];print(r,c['supplierId'],c['rotation'],xy(c),[i['pinNumber']for i in c['pins'] if i['noConnected']])
  assert c['supplierId']==dev['number']and c['uniqueId']==a['uniqueId']and c['footprint']['name']==dev['footprint']
  if c['rotation']!=a['rotation']:push(pl,'component.modify',primitiveId=c['primitiveId'],preserveInstance=True,patch=dict(x=a['x'],y=a['y'],rotation=a['rotation']))
  else:assert all(xy(c)[k]==v for k,v in xy(a).items())
 save(out+'.book.json',pl)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

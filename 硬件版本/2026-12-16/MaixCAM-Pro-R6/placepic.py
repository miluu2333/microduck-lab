from match import *
def place(p,prior,tag):
 n=int(p=='b');z=items(prior,p);pl=book(p,tag)
 assert set(z)==set(items('base',p))-set(gone[p])
 for r,num in new[p].items():
  v=spec(num);c=z[r];print(r,c['supplierId'],c['rotation'],xy(c),c['otherProperty'].get('Value'))
  assert c['supplierId']==num and c['uniqueId']==before[r]['props']['Unique ID']and c['footprint']['name']==v['footprint']
  x,y,rot=c['x'],c['y'],c['rotation']
  if r.startswith('RP'):x,y,rot=840,315,0
  elif r==f'R{9+n*3}':x,y,rot=850,390,90
  elif r==f'R{10+n*3}':x,y,rot=850,240,90
  elif r.startswith('C')and y!=250:rot=270
  if (x,y,rot)!=(c['x'],c['y'],c['rotation']):push(pl,'component.modify',primitiveId=c['primitiveId'],preserveInstance=True,patch=dict(x=x,y=y,rotation=rot))
 push(pl,'netflag.create',x=850,y=190,net='GND',rotation=0,kind='ground')
 save(tag+'.book.json',pl)
if __name__=='__main__':place(*sys.argv[1:])

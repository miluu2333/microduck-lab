from detail import *
parts={};drefs={};fp={};pages={}
for u in types['SCH_PAGE'][:6]:
 t=docs[u];
 for i,v in attrs(t).items():
  ref=v.get('Designator');
  if not ref:continue
  dc=t['COMPONENT'][i]['attrs'].get('DeviceName');dev=v.get('Device') or (json.loads(dc)['uuid'] if dc else '');data=docs.get(dev,{}).get('META',{}).get('META',{});f=v.get('Footprint') or data.get('attributes',{}).get('Footprint');parts[ref]=v;drefs[ref]=dev;fp[ref]=f;pages[ref]=t['META']['META']['title'];
if __name__=='__main__':
 for f in set(fp.values()):
  rs=[r for r,k in fp.items() if k==f];print(','.join(rs),f,end=' ');
  if f not in docs:print('NA');continue
  ft=docs[f];print(ft['META']['META']['title'],end=' ');pts=[]
  for p in ft['POLY'].values():
   if p['layerId']!=3:continue
   xy=p['path'];
   if 'L' in xy and 'ARC' not in xy:
    xy=[mm(x) for x in xy if not isinstance(x,str)];pts+=list(zip(xy[::2],xy[1::2]));
  if pts:print([(min(z),max(z)) for z in zip(*pts)],end=' ')
  print([(p['num'],mm(p['centerX']),mm(p['centerY'])) for p in ft['PAD'].values()][:3]);

from detail import *
for u in types['SCH_PAGE'][:6]:
 t=docs[u];print(t['META']['META']['title'],set(str(v['value']) for v in t['ATTR'].values() if v['key'] in ['NET','Name'] and '=' not in str(v['value'])));
 if u==types['SCH_PAGE'][1]:
  print('lines',[(l['startX'],l['startY'],l['endX'],l['endY']) for l in t['LINE'].values() if l['startY']<-520 or (l['startX']>=450 and l['startX']<=570)]);print(attrs(t)['2b760dd2957dd291']);
sy=docs['4bbe40b70d0e3cca'];print(sy.keys());print([(attrs(sy)[i],p['x'],p['y']) for i,p in sy['PIN'].items()]);print([(mm(min(v['path'][0][3::2])),mm(max(v['path'][0][3::2])),mm(min(v['path'][0][4::2])),mm(max(v['path'][0][4::2]))) for v in a['FILL'].values()]);print([ (p['layerId'],p['path'][0][:5]) for p in b['FILL'].values()]);
for i in b['COMPONENT']:
 d=b['COMPONENT'][i];v=attrs(b)[i];
 if v['Designator'].startswith(('S','K')):print(v['Designator'],mm(d['x']),mm(d['y']),str(list(docs[v['Footprint']]['PAD'].values()))[:140])

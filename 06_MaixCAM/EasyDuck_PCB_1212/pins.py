from detail import *
for u in types['SCH_PAGE'][3:6]:
 t=docs[u];print(t['META']['META']['title']);
 for i,v in attrs(t).items():
  if v.get('Designator') in ['U1','U9','U2','U3','R299','J7','U10','Q9','CN15','J1','J2','U7','U8','R6','R19'] or v.get('Name') in ['VCC5V0_SYS','VCC8.4V','VBAT','DATA','TX_ENABLE']:
   m=t['COMPONENT'].get(i,{});sym=docs[v.get('Symbol')];print(v.get('Designator',v.get('Name')),m['x'],m['y'],m['rotation'],m['isMirror'],[(attrs(sym)[p].get('Pin Number'),z['x'],z['y']) for p,z in sym['PIN'].items()][:4]);
 if u==types['SCH_PAGE'][5]:print([(v['startX'],v['startY'],v['endX'],v['endY']) for v in t['LINE'].values()][:70]);
print('counts', [len([v for v in attrs(docs[u]).values() if v.get('Designator')]) for u in types['SCH_PAGE'][:6]]);print('types',[(v.get('title'),v.get('board')) for i in types['SCH'] for v in docs[i]['META'].values()]);print('fp',[(docs[i]['META']['META']['title']) for i in types['FOOTPRINT'] if 'IND' in docs[i]['META']['META']['title']]);print('device',str(docs['2e86e677431c621d']['META'])[:260]);

from detail import *
for u in types['SCH_PAGE'][3:6]:
 t=docs[u];print(t['META']['META']['title']);
 for i,v in attrs(t).items():
  if v.get('Designator') in ['U1','U9','U2','U3','R299','J7','U10','Q9','CN15','J1','J2','U7','U8'] or v.get('Name') in ['VCC5V0_SYS','VCC8.4V','VBAT','DATA','TX_ENABLE']:
   m=t['COMPONENT'].get(i,{});print(v.get('Designator',v.get('Name')),v.get('Symbol'),m.get('x'),m.get('y'),m.get('rotation'), v.get('Supplier Part'),v.get('Device'),str(m.get('attrs'))[:115]);
 if u==types['SCH_PAGE'][5]:print([(v['startX'],v['startY'],v['endX'],v['endY']) for v in t['LINE'].values()][:70]);
for k in ['DEVICE','SYMBOL']:
 print([(i,d['META']['META']['title']) for i in types[k] if any(x in (d:=docs[i])['META']['META']['title'] for x in ['74LVC','8113','292253'])]);

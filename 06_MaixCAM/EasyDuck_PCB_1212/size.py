from detail import *
import shapely as sh
p=list(a['POLY'].values())[-1]['path'];print(set(x for x in p if isinstance(x,str))); p=[x*0.0254 for x in p if not isinstance(x,str)];poly=sh.Polygon(list(zip(p[::2],p[1::2])));print(poly.bounds,poly.area,poly.is_valid,poly.simplify(.18));
for i in a['COMPONENT']:
 d=a['COMPONENT'][i];v=att[i];f=docs[v['Footprint']];ref=v['Designator'];
 if ref not in ['J1','J2','J3','J6','J15','L1','RP1','F1','C11','C2']:continue
 print(ref,round(d['x']*.0254,4),round(d['y']*.0254,4),f['META']['META']['title'],[(q['num'],mm(q['centerX']),mm(q['centerY']),mm(q['defaultPad']['width']),mm(q['defaultPad']['height'])) for q in f['PAD'].values()][:2],str([v['path'] for v in f['POLY'].values() if v['layerId'] in [3,48]])[:120]);
for u in types['SCH_PAGE'][:6]:
 t=docs[u];print(t['META']['META']['title'],[(v.get('Designator'),v.get('Value'),v.get('Manufacturer Part')) for v in attrs(t).values() if v.get('Designator') and v.get('Designator').startswith(('C3','C4','R6','R5','U1','R1','R4','R7','R2','C2','U2','L4','R299'))]);
print([(v['key'],v['value']) for v in docs[types['SCH_PAGE'][5]]['ATTR'].values() if v['key'] in ['NET','Name'] and '=' not in str(v['value'])]);print([(v['key'],v['value']) for v in docs[types['SCH_PAGE'][1]]['ATTR'].values() if v['key'] in ['NET','Name'] and '=' not in str(v['value'])]);print([(i,d['path'][:3]) for i,d in a['FILL'].items()]);
for i in b['COMPONENT']:
 if attrs(b)[i]['Designator']=='S1':print(str(docs[attrs(b)[i]['Footprint']]['FILL'])[:250]);


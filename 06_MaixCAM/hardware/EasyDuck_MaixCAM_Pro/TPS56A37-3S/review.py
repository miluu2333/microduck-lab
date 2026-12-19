from wire import *
from html import escape
from zipfile import ZipFile
from xml.etree import ElementTree as ET
for i,n in enumerate(N):
 w,flags=plan(i);data=read('readback-'+n+'.json');out=['<svg xmlns="http://www.w3.org/2000/svg" width="1470" height="720" viewBox="60 0 1040 495"><rect x="60" width="1040" height="495" fill="white"/><g font-family="Segoe UI,Microsoft YaHei,sans-serif">'];txt=lambda x,y,t,k=9:out.append(f'<text x="{x}" y="{y}" font-size="{k}" fill="#192d47">{escape(str(t))}</text>');line=lambda pts,color='#08705c':out.append('<polyline points="'+' '.join(f'{x},{725-y}' for x,y in pts)+f'" stroke="{color}" stroke-width="1.4" fill="none"/>');txt(88,24,'EasyDuck  /  '+titles[i]+'  /  TPS56A37RPAR  /  3S → 7.38 V',17);txt(88,43,'稳压核心回读图 · 接口改线以工程审查状态为准',10)
 pts_count={}
 for net,pts in w:
  line(pts)
  for pt in set(pts):pts_count[pt]=pts_count.get(pt,0)+1
 for pt,count in pts_count.items():
  if count>=2:out.append(f'<circle cx="{pt[0]}" cy="{725-pt[1]}" r="1.75" fill="#08705c"/>')
 for net,x,y,k in flags:
  if k=='ground':line([(x-4,y),(x+4,y)]);line([(x-2,y-2),(x+2,y-2)])
  else:txt(x-18,722-y,net)
 for a in data:
  r=a.get('designator','');
  if not r or r[0] not in 'UFLRC':continue
  x,y=a['x'],a['y']; vv=a.get('otherProperty',{}).get('Value','') or a.get('otherProperty',{}).get('Capacitance',''); pins=a['pins'];kind=r[0]; outline='#23435c'
  if kind=='U':
   out.append(f'<rect x="465" y="215" width="70" height="60" fill="#ecf4fa" stroke="{outline}"/>');txt(465,209,r+' TPS56A37',9)
   for pin in pins:
    px,py=pin['x'],pin['y']; left=px<500;line([(px,py),(465 if left else 535,py)],outline);txt(467 if left else 509,728-py,pin['pinName'],6)
   continue
  line([(x-20,y),(x-7,y)],outline);line([(x+7,y),(x+20,y)],outline)
  if kind=='C':
   line([(x-7,y),(x-2,y),(x-2,y+5),(x-2,y-5)],outline);line([(x+7,y),(x+2,y),(x+2,y+5),(x+2,y-5)],outline)
  elif kind=='L':out.append(f'<path d="M{x-7} {725-y} q2 -6 4 0 q2 -6 4 0 q2 -6 4 0 h2" fill="none" stroke="{outline}"/>')
  else:out.append(f'<rect x="{x-7}" y="{722-y}" width="14" height="6" fill="white" stroke="{outline}"/>')
  v=next((key for ref,key,*_ in spec(i) if ref==r),'');v={'0451010.MRL':'10 A','XAL1010-472':'4.7 µH','52.3k_0603':'52.3 kΩ','113k_0603':'113 kΩ','10k_0603':'10 kΩ','C14663':'100 nF','GRM32ER71E226KE15L':'22 µF','100pF_0603_C0G':'100 pF'}.get(v,'');txt(x-16,718-y,r+'  '+v,8)
 out.append('</g></svg>');svg=''.join(out);ET.fromstring(svg);(D/(n+'-core.svg')).write_text(svg,encoding='utf8')
with ZipFile(D/'EasyDuck-3S-7V4-review.epro2') as z:print(z.testzip(),len(z.namelist()))

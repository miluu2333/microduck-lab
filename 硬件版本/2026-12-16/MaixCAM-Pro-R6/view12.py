from header12 import *
from pathlib import Path
out=Path('D:/资料/2026-12-17/MaixCAM-Pro-J2复位');out.mkdir(exist_ok=True,parents=True)
s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 970" width="1600" height="970" font-family="Microsoft YaHei, sans-serif"><rect width="1600" height="970" fill="#0b1422"/>']
def label(x,y,t,size=24,col='#eaf3ff'):s.append(f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}">{t}</text>')
label(62,68,'MaixCAM Pro   /   排针复位与局部走线',38)
label(1240,62,'离线预览 · 尚未写入',25,'#ffc561')
for x,t,col in [(65,'顶层信号','#ff827a'),(295,'底层信号','#50c7ff'),(530,'内层 3.3 V','#a18fff')]:label(x,132,'━  '+t,24,col)
label(895,132,'J2    180°     /     J7    90°   →   右移 5.08 mm')
def lines(pts,col,w):
 a=' '.join(str(x)+','+str(y)for x,y in pts);s.append(f'<polyline points="{a}" stroke="{col}" fill="none" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"/>')
s.append('<clipPath id="crop"><rect x="46" y="175" width="1508" height="680"/></clipPath><g clip-path="url(#crop)"><g transform="translate(-1850 819) scale(1.36 -.76)"> </g><g transform="translate(-500 826) scale(.8 -.8)">')
lines(data['outline']['points'],'#b885e5',4)
for n,l,w,pts in routes:lines(pts,{1:'#ff827a',2:'#50c7ff',16:'#a18fff'}[l],w)
v=c['lines'][117];lines([(v['startX'],v['startY']),(v['endX'],v['endY'])],'#a18fff',30)
for r in ['J2','J7']:
 b=j[r]['bbox'];x,y,u,v=b.values();lines([(x,y),(x,v),(u,v),(u,y),(x,y)],'#82dfb6',3)
 for i,p in pads(j[r]).items():
  x,y=pt(r,i);col='#f5d994' if p['net']!='GND' else '#a1b6c8'
  s.append(f'<g transform="translate({x} {y}) scale(1 -1)"><rect x="-30" y="-30" width="60" height="60" rx="{2 if i==1 else 30}" fill="{col}"/><text y="10" text-anchor="middle" font-size="29" font-weight="bold" fill="#071522">{i}</text></g>')
s.append('</g></g>')
label(70,245,'J2 → J7    /    信号引脚',26,'#82dfb6')
for i,((a,b),n) in enumerate(zip(pairs,nets)):label(76,298+i*49,f'{a} → {b}');label(235,298+i*49,n)
label(510,702,'与 J1 同排  →',25,'#82dfb6');label(1110,555,'J2',26,'#82dfb6');label(1220,230,'J7',26,'#82dfb6')
label(62,920,'仅显示排针及相关走线   /   顶视图   /   隐去覆铜和其他器件   /   数字为焊盘编号',23,'#a7bdd4')
s.append('</svg>');(out/'J2-J7.svg').write_text(''.join(s),encoding='utf8')

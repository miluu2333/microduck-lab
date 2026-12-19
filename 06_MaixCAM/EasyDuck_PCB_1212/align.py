from plan import *
import pathlib,zipfile,xml.etree.ElementTree as ET
out=pathlib.Path('交付');s=['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="148mm" viewBox="0 0 210 148"><rect width="210" height="148" fill="white"/><g font-family="Microsoft YaHei, sans-serif" fill="#153642">']
def text(x,y,t,z=3.4):s.append(f'<text x="{x}" y="{y}" font-size="{z}">{t}</text>')
text(13,15,'EasyDuck    /    MaixCAM Pro      1:1 装配对位图',5.5);text(13,23,'单位 mm   ·   A5 横向，原尺寸打印，不要缩放。橙色为拟新增结构，不可用于加工。')
for j in range(2):
 x0=24+98*j;text(x0,37,('顶视投影   /   对准排针与板框','背面直视   /   左右镜像')[j]);s.append(f'<g transform="translate({x0+(62.6246 if j else 0)} 90) scale({-1 if j else 1} -1)" fill="none" stroke-width="0.13" stroke="#153642">')
 def poly(g,c='#153642'):
  xy=' '.join(f'{x:.4f},{y:.4f}' for x,y in g.exterior.coords);s.append(f'<polygon points="{xy}" stroke="{c}"/>')
 poly(board);poly(fan,'#dd6010');poly(cpu,'#297b9b');
 for h in holes:poly(h)
 for h in mount+[vent]:
  x,y=h.centroid.coords[0];r=.85 if h!=vent else 6.75;s.append(f'<circle cx="{x}" cy="{y}" r="{r}" stroke="#dd6010"/><path d="M{x-.55} {y}h1.1 M{x} {y-.55}v1.1"/>')
 for ref in ['J1','J2','J7','CN15']:
  poly(geom[ref],'#558980');
  for p in pads[ref]:poly(p,'#558980')
 s.append('</g>')
text(13,103,'CPU 中心：X 31.447 / Y 13.472（顶视左下角起算）    ·    蓝色 9 × 9 为 SG2002 封装投影')
text(13,111,'候选：15 × 15 风扇，Ø13.5 通风口，孔距 12 × 12，4 × Ø1.7；风扇型号和净高未确认。')
text(13,119,'绿色：J1、J2、J7、CN15。比对实际装配面及 1 脚方向，不要将背面图当成板框坐标导入。')
s.append('<path d="M14 128v4m0 -2h50m0 -2v4" fill="none" stroke="#153642" stroke-width="0.2"/>');text(70,131,'50 mm 校准线    /    若实测长度不符，禁止用此打印件定位。');s.append('</g></svg>');p=out/'1比1对位.svg';p.write_text(''.join(s),encoding='utf8');ET.parse(p)

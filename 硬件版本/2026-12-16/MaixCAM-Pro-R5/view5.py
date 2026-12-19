from cu5 import *
from maps5 import pal
from html import escape
from pathlib import Path
names5={'VBAT_3S':'电池输入','VIN_LEFT':'A 路输入','VIN_RIGHT':'B 路输入','VIN_AUX':'辅助电源输入','CSP_LEFT':'A 路采样前','CSP_RIGHT':'B 路采样前',R:'舵机母线','GND':'地','DATA':'舵机数据','MAIX_3V3':'主控 3.3 V','VCC5V0_SYS':'系统 5 V','FAN_5V':'风扇 5 V','TOF_SPI4_SCK':'ToF 时钟','TOF_SPI4_MISO':'ToF 返回数据','TOF_SPI4_MOSI':'ToF 发送数据','TOF_SPI4_CS':'ToF 片选','SW_LEFT':'A 路开关节点','SW_RIGHT':'B 路开关节点','FB_RIGHT':'B 路反馈','FB_LEFT':'A 路反馈','MAIX_UART1_RX':'UART 接收','MAIX_UART1_TX':'UART 发送'}
pal.update({g:'#225553',v:'#ff6f61',l:'#469de7',r:'#41c7c0',aux:'#afce64',pa:'#aa88ed',pb:'#f471b9',s5:'#ffce54',fan:'#ffdb92',ma:'#d2a9ff',R:'#ff963e','DATA':'#d3f35b','SW_LEFT':'#ba5075','SW_RIGHT':'#ba5075','TOF_SPI4_CS':'#e59fff','TOF_SPI4_MOSI':'#ffcf50','TOF_SPI4_MISO':'#60d6f4','TOF_SPI4_SCK':'#a7f37e'})
def col(n):return pal.get(n,'#d9e9e8')
def tx(p):return ' '.join((f'{s:.3f}'.rstrip('0').rstrip('.') or '0') for s in p)
def data(z,eps=.004):
 z=z.simplify(eps,preserve_topology=True)
 rings=[]
 for o in sh.get_parts(z):
  for r0 in [o.exterior,*o.interiors]:
   rings.append('M'+' '.join(tx(pt)for pt in list(r0.coords)[:-1])+'Z')
 return ''.join(rings)
def keylabels(la):
 all1=[(3.7,33.63,'U3'),(3.7,23.21,'U2'),(3.7,12.8,'U9'),(12.3,1.08,'J1'),(47.8,1.07,'J2'),(49.1,17.19,'J7'),(58.88,32.17,'J6')]
 all1+= {1:[(11.4,30.1,'R28'),(30.2,27.24,'U5'),(20.36,35.02,'L2'),(46.53,43.61,'F1'),(46.53,39.44,'F2'),(38.31,40.06,'F4')],2:[(15.89,30.08,'R27'),(24.05,27.29,'U4'),(15.32,21.7,'L1'),(46.48,15.8,'U10')],15:[],16:[(13.6,16.66,'7.4 V'),(43.42,37.31,'VIN A'),(47.6,12.2,'5 V')]}[la]
 z=''
 for x,y,label in all1:
  w=.64*len(label)+.95
  z+=f'<g transform="translate({x} {y}) scale(1 -1)"><rect x="{-w/2}" y="-.755" width="{w}" height="1.51" rx=".34" fill="#071622" fill-opacity=".91"/><text text-anchor="middle" y=".34" fill="#f0f4f6" font-size=".97" font-weight="600" font-family="Consolas,monospace">{label}</text></g>'
 return z
def draw(b,la):
 shape=data(board,.005)
 z=[f'<svg viewBox="-1 -1.1 64.625 48.3" xmlns="http://www.w3.org/2000/svg" class="pcb" data-layer="{la}" preserveAspectRatio="xMidYMid meet"><g transform="translate(0 46.098) scale(1 -1)" fill-rule="evenodd" stroke-linejoin="round"><path fill="#122336" d="{shape}"/>']
 order=['poured','spoke','fill','line','td','pad','via']
 for obj in sorted(b.obs,key=lambda j:order.index(j['ty'])):
  if obj['l'] not in [12,la]:continue
  n=obj['n'];t=obj['ty'];idx=obj['key']
  geom=obj['geom'];fi=col(n)
  base=f'data-net="{n}" fill="{fi}" class="cu {t}"'
  if t=='pad':
   base+=f' data-ref="{idx}" stroke="#d0e1e2" stroke-width=".047"'
   hint=f'{idx} · {n or "未分配网络"}'
  elif t=='via':
   base+=' stroke="#b3ced3" stroke-width=".035"'
   hint=f'{n} · 过孔 Ø{obj["d"][2]:.3f} mm'
  elif t=='line':hint=f'{n} · 线宽 {obj["d"][2]:.3f} mm'
  else:hint=n
  if t=='line':
   pts=obj['d']
   z.append(f'<path {base} d="M{tx(pts[0])}L{tx(pts[1])}" stroke="{fi}" stroke-width="{pts[2]}" stroke-linecap="round"><title>{escape(hint)}</title></path>')
  elif t=='via':
   (x,y),od,h=obj['d']
   z.append(f'<circle {base} cx="{x:.4f}" cy="{y:.4f}" r="{od*.5:.4f}"><title>{hint}</title></circle>')
  else:
   z.append(f'<path {base} d="{data(geom)}"><title>{escape(hint)}</title></path>')
 z.append('<g fill="#07131f" pointer-events="none">')
 for s in holes:z.append('<path stroke="#496373" stroke-width=".033" d="'+data(s)+'"/>')
 for s in drills.values():z.append('<path d="'+data(s)+'"/>')
 for o in b.obs:
  if o['ty']=='via':
   (x,y),od,h=o['d'];z.append(f'<circle cx="{x:.4f}" cy="{y:.4f}" r="{h/2:.4f}"/>')
 z.append(f'</g><path d="{shape}" fill="none" stroke="#8faebe" stroke-width=".077"/><g class="marker" pointer-events="none">'+keylabels(la)+'</g></g></svg>')
 return ''.join(z)
def main():
 b=normalize('final16');meta=read('final16-after-drill.json')
 for m in meta:
  m['title']=names5.get(m['net'],'');m['col']=col(m['net'])
 page=Path('view5-template.html').read_text('utf-8-sig').replace('[[DATASET]]',json.dumps(meta,ensure_ascii=False,separators=(',',':')))
 for la in layers:page=page.replace('[[BOARD'+str(la)+']]',draw(b,la))
 assert '[['not in page.replace('[[','[|',0) or '[[BOARD'not in page
 Path('交付/MaixCAM_Pro_R5.html').write_text(page,'utf-8')
if __name__=='__main__':main()


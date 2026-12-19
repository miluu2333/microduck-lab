from map3 import *
from PIL import Image,ImageDraw,ImageFont
import csv
out=Path('R3'); d=json.loads((out/'review2.json').read_text(encoding='utf-8-sig'));q=get('R3/EasyDuck_R3_Layout.epro2')[pcb];aa=at(q);ref={k:aa[k]['Designator'] for k in q['COMPONENT']};nn={}
for k,v in q['PAD_NET'].items():
 _,pid,num,_=json.loads(k);nn[ref[pid],num]=v.get('padNet') or ''
expected={(r,k):v or '' for r,p in N.items()for k,v in p.items()};print(len(ref),len(nn),len(expected),nn==expected);assert set(ref.values())==set(N) and all(q['COMPONENT'][pid]['attrs']['Unique ID']==props[r]['Unique ID'] for pid,r in ref.items());print('diff',[(k,v,nn.get(k))for k,v in expected.items() if nn.get(k)!=v][:8]);print('DRC',json.load(open('R3/drcfinal.json'))['counts'])
with (out/'R3_pincheck.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f);w.writerow(['位号','引脚','原理图网络','PCB网络','一致']);w.writerows([[r,n,v,nn.get((r,n)),nn.get((r,n))==v]for (r,n),v in sorted(expected.items())])
im=Image.new('RGB',(3400,1580),'#eff4f5');g=ImageDraw.Draw(im)
def text(x,y,t,z=36,col='#163946',b=False):g.text((x,y),t,font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',z),fill=col,anchor='lm')
text(94,83,'EasyDuck    /    MaixCAM Pro     R3',58,b=True);text(2530,83,'四层布局评审   ·   未布线',42,'#9b451c',True)
for i in [0,1]:
 ox=225+1670*i;oy=1270;sc=.0254*19.7
 def xy(x,y):return round(ox+((2465.5353-x) if i else x)*sc),round(oy-y*sc)
 def box(x1,y1,x2,y2):
  a,b=xy(x1,y1);c,e=xy(x2,y2);return (min(a,c),min(b,e),max(a,c),max(b,e))
 def poly(path):
  seq=[p for p in path if isinstance(p,(int,float))];return [xy(x,y)for x,y in zip(seq[::2],seq[1::2])]
 text(ox,190,['顶面   /   TOP','背面直视   /   BOTTOM'][i],41,b=True);g.polygon([xy(x,y)for x,y in d['outline']['points']],fill='#0a5551',outline='#16383b',width=4)
 for c in d['components']:
  if c['layer']!=i+1:continue
  r=c['designator'];bounds=box(*[c['bbox'][k] for k in ['minX','minY','maxX','maxY']]);color='#b46132' if r in ['SW1','U7'] else '#256f77' if r.startswith(('J','CN')) or r in ['U9','U2','U3'] else '#1b3745';g.rounded_rectangle(bounds,4,fill=color,outline='#adc9ca',width=2)
 for c in d['components']:
  for p in c['pads']:
   if p['layer']not in [12,i+1]:continue
   if p['shape'][0]=='POLYGON':g.polygon(poly(p['shape'][1]),fill='#edc67c');continue
   x,y=p['x'],p['y'];w,h=p['width']/2,p['height']/2;fn=g.ellipse if p['shape'][0]=='ELLIPSE' else g.rectangle;fn(box(x-w,y-h,x+w,y+h),fill='#edc67c')
   if p['layer']==12:g.ellipse(box(x-w*.45,y-h*.45,x+w*.45,y+h*.45),fill='#132e3a')
 for m in d['copper']['fills']:g.polygon(poly(m['source']),fill='#eff4f5',outline='#cbe1df',width=2)
 if i:g.rectangle(box(*[t/.0254 for t in (23.9469,5.9715,38.9469,20.9715)]),outline='#ffb05e',width=4)
g.line((90,1355,3310,1355),fill='#aac3c7',width=2);text(94,1422,'62.625 × 46.098 mm    /    89 个器件    /    248 个焊盘    /    橙色为双开关与背面风扇占位，外框为器件包络。',36);text(94,1501,'风扇候选：15 × 15 mm，孔距 12 mm，中央风口 Ø13.5 mm。预览不显示丝印；孔距和装配高度待实物核对。',34)
im.save(out/'R3_no_silk.png');Image.open(out/'R3_no_silk.png').verify()

from base6 import *
import shapely as sh,pymupdf as fitz
data=read('review10.json');dev={v['designator']:v for v in data['components']};u=dev['U5'];doc=fitz.open();pg=doc.new_page(width=918,height=529)
def col(s):return tuple(v/255 for v in bytes.fromhex(s))
def text(x,y,t,c='193747',sz=11,bold=False,align=0):
 f=('china-s' if not t.isascii()else 'hebo'if bold else 'helv')
 pg.insert_text((x-align*fitz.get_text_length(t,fontname=f,fontsize=sz),y),t,fontname=f,fontsize=sz,color=col(c))
def rect(x,y,X,Y,fg,bg,opacity=1,dashes=None):
 pg.draw_rect((x,y,X,Y),color=col(fg),fill=col(bg),width=1,fill_opacity=opacity,dashes=dashes)
text(21,30,'U5',sz=20,bold=True);text(58,30,'反馈网络  |  正反面投影对照',sz=17)
text(898,27,'EasyDuck    /    NDP23A5QB    /    B',sz=12,bold=True,align=1)
text(22,51,'两图都从顶面看。黄色为开关节点，蓝色为背面反馈焊盘，浅灰为顶层器件。',sz=11)
for j in range(2):
 off=21+j*446;cx=off+212;cy=352;s=31
 def P(x,y):return cx+x*s,cy-y*s
 def box(x,y,w,h,stroke,fill,alpha=1,dash=None):
  rect(*P(x-w/2,y+h/2),*P(x+w/2,y-h/2),stroke,fill,alpha,dash)
 def tx(x,y,t,c='e8f0f3',sz=10):text(*P(x,y),t,c,sz,True,.5)
 def local(v):return (v['x']-u['x'])*.0254,(v['y']-u['y'])*.0254
 rect(off,68,off+430,466,'112d39','112d39')
 text(off+14,92,['01    现场位置','02    建议位置'][j],'ffffff',13)
 for x in range(-6,7):
  for y in range(-3,8):pg.draw_circle(P(x,y),.62,fill=col('48636d'),color=None)
 for r in ['C25','R12']:
  t=dev[r];x,y=local(t);a=t['bbox'];box(x,y,(a['maxX']-a['minX'])*.0254,(a['maxY']-a['minY'])*.0254,'69828c','294755',.45)
  tx((-4.95 if j else x-2.25),y-.11,r,'c1d5d9')
 box(0,0,5,5,'b9ccd4','244452',.45)
 tx(-1.3,-3.49,'U5   /   QFN 5 x 5')
 tx((3.9 if j else .1),7.39,'R28   /   CSP + CSN','93aeb6')
 fb=[]
 for r in ['U5','RP2','R13']:
  t=dev[r];x,y=local(t);dx=dy=0
  if j and r=='RP2':dy=3.75
  if j and r=='R13':dx=.30;dy=3.32
  if r!='U5':
   b=t['bbox'];w=(b['maxX']-b['minX'])*.0254;h=(b['maxY']-b['minY'])*.0254
   box(x+dx,y+dy,w,h,'69e2ce','197066',.13,'[4 2] 0')
   tx(x+dx-(3.03 if r=='RP2'else -1.4),y+dy-.14,r,'7aead2',12)
  for p in t['pads']:
   i=p['padNumber'];a,b=local(p)
   if p['shape'][0]=='POLYGON':
    if i!='23':continue
    pts=[n for n in p['shape'][1]if type(n)!=str]
    sw=sh.Polygon([((xa-u['x'])*.0254,(ya-u['y'])*.0254)for xa,ya in zip(pts[::2],pts[1::2])]);x0,y0,x1,y1=sw.bounds
    box((x1+x0)/2,(y1+y0)/2,x1-x0,y1-y0,'ffbf57','b47620',.9);tx(1.1,-1.1,'SW','ffedb7',12);tx(1.1,-1.55,'23','ffedb7',10);continue
   if j and r=='R13':a,b=2*x-a,2*y-b
   a+=dx;b+=dy;w=p['width']*.0254;h=p['height']*.0254
   isfb=p['net']=='FB_RIGHT'
   c='64cfff'if isfb else '6ac4b2'if r!='U5'else 'bc8f4e'if p['net']=='SW_RIGHT'else '597780'
   box(a,b,w,h,c,c,.72)
   if isfb and r!='U5':
    g=sh.box(a-w/2,b-h/2,a+w/2,b+h/2).intersection(sw);print(r,i,round(g.area,3))
    if not g.is_empty:
     x0,y0,x1,y1=g.bounds;box((x1+x0)/2,(y1+y0)/2,x1-x0,y1-y0,'ff9783','dc5245',.9)
    fb.append((a,b))
   if r!='U5':tx(a,b-.1,i,'ffffff',9)
   if r=='U5'and i=='16':tx(a+.98,b-.11,'16 / FB','a7eaff',10)
 if j:
  xx,yy=P(1.61,3.55)
  pg.draw_circle((xx,yy),5,color=col('fff6ba'),fill=col('142831'),width=1.4)
  pg.draw_line((xx+4,yy+2),P(3.65,2.0),color=col('fff6ba'),width=.8);tx(4.39,1.7,'FB via','fff6ba')
 else:tx(4.49,0.1,'FB / SW','ff9783',12);pg.draw_line(P(3.35,.22),P(.8,.24),color=col('ff9783'),width=.9)
text(21,489,'红色为跨层投影重叠，不代表短路。右图按局部坐标试摆，未改动现场工程。',sz=11)
text(21,510,'参考方向：RP2 朝 R28 移 3.75 mm。R13 同向移 3.32 mm，右移 0.30 mm，旋转 180°。过孔位置需再按板厂规则校核。',sz=11)
out=here.parent/'MaixCAM-Pro-模块预览';pg.get_pixmap(matrix=fitz.Matrix(1.6,1.6)).save(out/'U5反馈对照.png')

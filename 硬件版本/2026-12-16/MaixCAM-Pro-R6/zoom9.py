from look9 import *
doc=fitz.open()
pg=doc.new_page(width=990,height=416)
def color(v):return tuple(i/255 for i in bytes.fromhex(v))
def text(x,y,t,sz=12,clr='192f42',bold=False):
 pg.insert_text((x,y),t,fontname='hebo'if bold else 'helv',fontsize=sz,color=color(clr))
def cn(x,y,t,sz=12,clr='192f42'):pg.insert_text((x,y),t,fontname='china-s',fontsize=sz,color=color(clr))
cn(22,31,'背面装配检查',20);text(774,30,'MAIXCAM PRO    /    PCB',12,'2d685d',True)
cn(22,54,'按当前坐标与标称尺寸投影，红色为干涉风险。背面沿用顶面坐标方向。',11)
for n,(cx,cy,ids,header,info) in enumerate([(11.9,39.9,['C17','SW1','U3'],'C17  /  SW1  /  U3','开关与电容重叠约 0.99 mm，左侧示舵机座局部。'),(41.25,27.1,['C14','C3','D60'],'C14  /  C3  /  D60','两个小器件的中心都在电容外径以内。'),(13.1,19.5,['C2','C27'],'C2  /  C27.2','顶面电容的通孔脚落入背面电容本体范围。')]):
 x=21+n*325
 pg.draw_rect((x,76,x+300,355),color=None,fill=color('142b39'))
 text(x+12,97,header,12,'ffffff',True)
 def xy1(a,b):return (x+150+(a-cx)*17,232-(b-cy)*17)
 def rect(a,b,w,h,fill):pg.draw_rect(fitz.Rect(xy1(a-w/2,b+h/2),xy1(a+w/2,b-h/2)),color=color(fill),fill=color(fill),fill_opacity=.38,width=1.4)
 def circle(a,b,r,fill):pg.draw_circle(xy1(a,b),17*r,color=color(fill),fill=color(fill),fill_opacity=.3,width=1.4)
 for r in ids:
  a,b=pt(cs[r]);fg='50d4c0'if r==ids[0]else 'ff856e'
  if r=='C27':
   a,b=pt(cs[r]['pads'][0]);circle(a,b,.8,fg);circle(a,b,.36,'ffcfab')
  if r=='U3':rect(6.1,35.69,5.58,3.12,'ffbd78')
  if r=='SW1':rect(a,b,8.7,4.4,fg)
  if r=='C17':circle(a,b,4,fg)
  if r=='C14':circle(a,b,5,fg)
  if r=='C2':circle(a,b,3.15,fg)
  if r=='C3':rect(a,b,.5,1,fg)
  if r=='D60':rect(a,b,1.3,1.8,fg)
  dx,dy=xy1(a,b);ox,oy={'U3':(-21,-16),'C3':(-4,28),'D60':(-28,-24),'C27':(19,4)}.get(r,(-11,4))
  text(dx+ox,dy+oy,'C27.2'if r=='C27'else r,11,'ffffff',True)
 cn(x,381,info,11)
pg.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save('clearance9.png')
doc.save('clearance9.pdf')

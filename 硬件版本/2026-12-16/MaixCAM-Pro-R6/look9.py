from switch9 import *
import pymupdf as fitz
d=read('look9b.json');cs={c['designator']:c for c in d['components']};u=.0254
def pt(c):return c['x']*u,c['y']*u
def bbox(c):
 b=c['bbox'];return tuple(b[k]*u for k in ['minX','minY','maxX','maxY'])
def paint(la):
 s=10; pg=pdf.new_page(width=735,height=565)
 def v(x,y):return (s*(x+3),s*(53-y))
 def col(t):return tuple(bytes.fromhex(t)[j]/255 for j in range(3))
 def rect(x,y,w,h,color,fill=None):
  pg.draw_rect(fitz.Rect(v(x-w/2,y+h/2),v(x+w/2,y-h/2)),color=col(color),width=.7,fill=col(fill)if fill else None)
 def txt(x,y,t,size=9,color='f9fbfa'):
  a,b=v(x,y);pg.insert_text((a-fitz.get_text_length(t,fontsize=size)/2,b+size*.34),t,fontsize=size,color=col(color))
 rect(34,25,75,60,'101b27','101b27')
 pg.draw_polyline([v(x*u,y*u) for x,y in d['outline']['points']],color=col('73b9a7'),fill=col('153632'),closePath=True)
 for b in d['copper']['fills']:
  x,y,X,Y=bbox(b);pg.draw_circle(v((x+X)/2,(y+Y)/2),s*(X-x)/2,color=col('789894'),fill=col('101b27'))
 txt(31,51,'MAIXCAM PRO     /     '+('TOP'if la==1 else 'BOTTOM')+'     /     XY VIEW     /     FOOTPRINT STUDY',12)
 for r,c in cs.items():
  x,y=pt(c)
  if c['layer']==la:
   a,b,A,B=bbox(c);w,h=A-a,B-b;fg='8fcdbf';bg='235856'
   if r in ['L1','L2','L4','U4','U5','U10','R27','R28']:fg='ffbd68';bg='664623'
   if r in ['C17','SW1']:fg='ff8569';bg='66352c'
   if r in ['SW1','U7']:w,h=8.7,4.4
   elif r in ['C17','C27','C2','C14','C24']:
    w=h={'C2':6,'C14':10,'C24':10}.get(r,8)
    pg.draw_circle(v(x,y),w*s/2,color=col(fg),fill=col(bg),width=1)
   else:x,y=(a+A)/2,(b+B)/2
   if r not in ['C17','C27','C2','C14','C24']:rect(x,y,w,h,fg,bg)
  for q in c['pads']:
   if q['layer'] in [la,12]:
    a,b=pt(q);rect(a,b,min((q.get('width')or 22)*u,.96),min((q.get('height')or 22)*u,.96),'c4ae7d','b49958')
 for r,c in cs.items():
  if c['layer']!=la:continue
  a,b,A,B=bbox(c);x,y=pt(c)
  if A-a<2 and B-b<2:continue
  if r in ['SW1','U7']:y+=1.2
  txt(x,y,r,9 if A-a>4 else 6)
 if la==2:
  rect(12,41.34,5.45,1,'ff7760','f97058');txt(11.9,48.4,'SW1 / C17    ~1 mm overlap',11,'ffac97')
 txt(32,-2,'Component estimates only   /   same axes on both sides   /   through-hole pads shown',9,'90b1b6')
pdf=fitz.open()
for la in (1,2):paint(la)
for i,page in enumerate(pdf):page.get_pixmap().save('boardlook'+str(i)+'.png')
print('gap mm',abs(pt(cs['SW1'])[1]-pt(cs['C17'])[1])-4-2.2)
for r in ['R27','U3','SW1','C17','C12','C27','U2','U4','U5','C2','J7','C14']:
 print(r,tuple(round(g,2)for g in bbox(cs[r])))

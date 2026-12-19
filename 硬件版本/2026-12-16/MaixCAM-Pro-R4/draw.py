from init4 import *
from PIL import Image,ImageDraw,ImageFont
import math
def render(filename,side,s=17,detail=True,viewport=False):
 im=Image.new('RGB',(round(66*s),50*s),'#f4f6f8')
 d=ImageDraw.Draw(im)
 def xy(x,y):return ((x+1.8)*s,(48.1-y)*s)
 def paint(o,c,line=None,w=1):
  if not o.is_empty:d.polygon([xy(*t)for t in o.exterior.coords],fill=c,outline=line,width=w)
 def label(x,y,name,sz=11,co='#142b3c'):
  f=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',sz)
  d.text(xy(x,y),name,font=f,anchor='mm',fill=co)
 paint(board,'#ffffff','#152d40',2)
 for x in range(0,63,5):
  d.line([xy(x,0),xy(x,46.1)],fill='#e8ebef')
  label(x,-.74,str(x))
 for y in range(0,47,5):
  d.line([xy(0,y),xy(62.5,y)],fill='#e8ebef')
  label(-.83,y,str(y))
 for z in holes+[fan]:paint(z,'#f1e7e6','#b36040')
 label(31.45,13.47,'FAN 15 x 15',15)
 for r,z in gg.items():
  if loc[r][3]!=side:continue
  co=['','#a5ccf1','#b6e6d1','#f2cea0','#d7c5ec'][group(r)] if r not in fixed else '#d6dce4'
  paint(z,co,'#436276')
 for ly,n,geom in traces:
  if ly==side:paint(geom,'#cc6984')
 for r,ps in pads.items():
  if loc[r][3]!=side and not th(r):continue
  for q,m in zip(ps,a[r]['pads']):
   net=m['net']
   c='#d99267' if th(r)else '#7d98ac'
   if net=='GND':c='#8f99a7'
   if net.startswith('CSP'):c='#6ec8bd'
   if net.startswith('+7'):c='#ff8884'
   if net.startswith('SW_'):c='#ecae00'
   if net.startswith('VIN_'):c='#c981b2'
   paint(q,c)
   if detail and q.area>2.4:
    label(*q.centroid.coords[0],m['padNumber'],11,'#ffffff')
 for r,z in gg.items():
  if loc[r][3]==side:
   label(*z.centroid.coords[0],r,round(0.8*s) if z.area>=9 else round(.62*s))
 im.save(filename)
if __name__=='__main__':
 if len(sys.argv)>1:setat(read(sys.argv[1]+'.json'))
 for i in [1,2]:render(('base' if len(sys.argv)==1 else sys.argv[1])+str(i)+'.png',i,15)


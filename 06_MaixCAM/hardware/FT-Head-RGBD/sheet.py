from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
p=Path(__file__).parent
im=Image.new('RGB',(1540,1270),'#eef3f6');d=ImageDraw.Draw(im)
navy='#142f40';teal='#087573';slate='#436070'
def txt(x,y,t,s=22,c=navy,b=False,anchor='lt'):
 d.text((x,y),t,font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',s),fill=c,anchor=anchor)
def picture(k,x,y,w,h):
 a=Image.open(p/('03-Visual/'+k+'.png'));a=a.crop(a.getbbox());a.thumbnail((w,h),Image.Resampling.LANCZOS)
 im.paste(a,(x+(w-a.width)//2,y+(h-a.height)//2),a)
def box(x,y,w,h,c='white'):
 d.rounded_rectangle((x,y,x+w,y+h),20,fill=c)
def number(x,y,k,label):
 d.ellipse((x,y,x+36,y+36),teal)
 txt(x+18,y+17,k,18,'white',True,'mm')
 txt(x+47,y+6,label,22,navy,True)
txt(47,32,'MicroDuck   /   飞特版双传感器头部',39,navy,True)
txt(49,92,'正对鸭脸看，左边是 RGB 相机，右边是 TOF100。主板留在躯干。',22,slate)
box(1220,38,274,57,'#d7eae8');txt(1357,65,'试装版  01   ·   单位 mm',20,teal,True,'mm')
box(40,146,772,518);box(830,146,670,518)
txt(69,174,'装配示意',26,navy,True);txt(68,216,'原上壳、下壳与下巴保留',21,slate)
picture('hero',74,258,694,375)
txt(861,175,'GC4653',25,teal,True);txt(1464,175,'PMOD_TOF100',25,teal,True,'rt')
picture('front',858,223,614,357)
txt(1165,593,'镜头朝前，两个线口都在下方',21,slate,False,'mt')
box(40,683,1460,467)
txt(70,709,'分解顺序',25,navy,True)
txt(1460,712,'四颗 M2 连接面板和托板，传感器另行固定',21,slate,False,'rt')
picture('explode',75,757,1390,321)
for x,k,lab in [(148,'1','原头壳'),(563,'2','替换面板'),(889,'3','可拆托板'),(1189,'4','两块模块')]:number(x,1088,k,lab)
txt(48,1178,'试装假设    RGB 板 24 × 24    /    TOF 板 21 × 34    /    模块示意尺寸与光心未实测',23,navy,True)
txt(49,1221,'先用 00-Gauge 检查插头，再试托板。装配图仅表示空间关系，未画出完整走线、固定胶垫与头颈舵机。',20,slate)
im.save(p/'头部装配示意.png')
im.resize((924,762)).save(p/'03-Visual/preview.png')


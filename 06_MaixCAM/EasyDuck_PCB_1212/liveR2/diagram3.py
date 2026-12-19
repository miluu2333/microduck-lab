from audit3 import *
from PIL import Image,ImageDraw,ImageFont
import csv
src=T[pcb];aa=at(src);refs={k:aa[k]['Designator'] for k in src['COMPONENT']};nn={}
for k,v in src['PAD_NET'].items():
 _,pid,num,_=json.loads(k);nn[refs[pid],num]=v.get('padNet')or ''
assert nn=={(r,k):v or ''for r,p in N.items()for k,v in p.items()};print('pins',len(nn));print('mismatch',[(f,len([r for i,r in refs.items() if aa[i].get(f)!=props[r].get(f)]))for f in ['Footprint','Device']]);print('chan',sum(c['attrs'].get('Channel ID')!=props[refs[i]].get('Channel ID')for i,c in src['COMPONENT'].items()))
blue='#125762';bg='#F5F7F9';ink='#182C3C';grey='#526572';rust='#B94429';orange='#e45a31';teal='#087E79';W,H=2580,1470;im=Image.new('RGB',(W,H),bg);d=ImageDraw.Draw(im)
def font(s,b=False):return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',s)
def txt(x,y,t,z=30,c=ink,b=False,anchor='lm'):
 f=font(z,b);bounds=d.textbbox((x,y),t,font=f,anchor=anchor);assert bounds[0]>=0 and bounds[2]<=W,(t,bounds);d.text((x,y),t,font=f,fill=c,anchor=anchor)
def xy(p):return (round(220+p[0]*20),round(1215-p[1]*20))
def shape(p,c,edge,width=3):d.polygon([xy(v) for v in p.exterior.coords],fill=c,outline=edge,width=width)
def dash(p,c):
 for x,y in zip(p.exterior.coords,list(p.exterior.coords)[1:]):
  x=xy(x);y=xy(y);l=math.dist(x,y)
  for n in range(0,int(l),23):d.line([tuple(a+(b-a)*t/l for a,b in zip(x,y))for t in [n,min(n+13,l)]],fill=c,width=5)
def dot(pt,c):
 x,y=xy(pt);d.ellipse([x-9,y-9,x+9,y+9],fill=c,outline='white',width=2)
txt(78,75,'EasyDuck   /   MaixCAM Pro 扩展板     R3 实测核查',51,ink,True);txt(2500,76,'2026-12-13     只读复核   ·   未布线',31,grey,False,'rm');d.line((75,140,2500,140),fill='#cbd5dc',width=3)
shape(board,'#DDE9E9',blue,5);special={'U9':'U9','U2':'U2','U3':'U3','J6':'J6','U7':'U7','SW1':'SW1','U10':'U10','CN16':'CN16','CN15':'CN15','J1':'J1','J2':'J2','F3':'F3','F4':'F4','J7':'J7'}
for k,v in A.items():
 if v['layer']!=2 and k!='F4':continue
 g=box(v);color=('#b74026'if k in ['U3','J6','U7']else '#176b70') if k in special else '#b3c8cb';shape(g,color,'#fff',2)
 if k in special:txt(*xy(g.centroid.coords[0]),k,22 if k in ['U10','F3','F4','CN16','CN15']else 28,'white',True,'mm')
for h in holes:shape(h,bg,ink,3)
fan=sh.box(31.4469-7.5,13.4715-7.5,31.4469+7.5,13.4715+7.5);dash(reg,'#7B43AD');dash(fan,orange);o=reg.centroid.coords[0];q=holes[4].centroid.coords[0];d.line([xy(o),xy(q)],fill=rust,width=4);dot(o,'#7B43AD');dot(q,orange);txt(840,842,'9.69 mm',25,rust,True);txt(840,1000,'Ø13.5',27,ink,True,'mm');txt(855,1266,'62.62 mm   /   长边',30,grey,True,'mm');txt(102,855,'左短边',25,ink,True,'mm');txt(1551,683,'右短边',25,ink,True,'mm');txt(80,1365,'顶视投影，未镜像。显示底面器件及顶面 F4，虚线为跨层对照，非实际走线。',28,grey)
for i,(y,title,rows,col)in enumerate([(238,'01   供电路径',[ 'J6 与 U7 的封装锚点相距 46.56 mm。','U7 控制 EN，并不承载三路舵机电流。','J6 正极至 F3 输入：48.73 mm。','F4 输出至 U10 输入：41.47 mm。'],rust),(610,'02   舵机出线',['U9 在左短边，U2 在右短边。','U3 单独朝上长边，三个接口未集中。','建议腾出右短边，三口同向。','原参考板三口中心距约 8.55 mm。'],teal),(975,'03   风扇与禁放区',['紫框：顶层旧禁放区 25 × 25 mm。','橙框：底面风扇预留 15 × 15 mm。','两者中心偏移 9.69 mm。','旧 CAD 用横梁固定，孔距 20 mm；','R3 用板上四孔，孔距 12 mm。'],'#7B43AD')]):
 txt(1720,y,title,37,col,True)
 for j,row in enumerate(rows):txt(1720,y+72+53*j,row,28,ink)
im.save(dest/'R3_review.png');Image.open(dest/'R3_review.png').verify()
with (dest/'R3_尺寸和器件.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f);w.writerow(['位号','型号','料号','面','X/mm','Y/mm','封装外框宽/mm','封装外框高/mm','管脚网络']);
 for k in sorted(A):
  v=A[k];x,y,X,Y=box(v).bounds;w.writerow([k,props[k].get('Manufacturer Part'),props[k].get('Supplier Part'),v['layer'],*rounded(center(k)),round(X-x,3),round(Y-y,3),'; '.join(n+':'+(p or 'NC')for n,p in N[k].items())])
print('saved')

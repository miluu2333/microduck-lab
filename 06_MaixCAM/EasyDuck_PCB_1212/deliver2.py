from plan2 import *
import sys,os,pathlib
from PIL import Image,ImageDraw,ImageFont
sys.path.append(os.path.join(os.environ['TEMP'],'codex-maixcam-pro-geometry','deps'));import ezdxf
out=pathlib.Path('R2_双开关');out.mkdir(exist_ok=True)
old={att[i]['Designator']:json.loads(d['attrs'].get('DeviceName','{}')).get('name','') for i,d in a['COMPONENT'].items()};different=[]
with open(out/'R2_位号核对与布局.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['位号','所属原理图或候选模块','参数','R2 型号或候选器件名','PCB_1 旧型号','核对状态（非网络一致性）','候选面','X mm','Y mm','图纸角度°','封装'])
 for r in sorted(set(old)|set(parts)):
  v=parts.get(r,{});m=v.get('Manufacturer Part') or docs.get(drefs.get(r),{}).get('META',{}).get('META',{}).get('title','');o=old.get(r,'');note='旧PCB独有' if r not in parts else '机械待定' if r not in pos else 'PCB未见同位号' if r not in old else '型号文本不同' if m!=o else '型号相同';note='移除候选' if r in removed else '新增候选' if r in ['SW1','F4','R20','R21','R22','R23','R24','R25','R26'] else '改值 220k' if r=='R6' else note;different.append(note);x,y,angle,l=pos.get(r,['','','','']);w.writerow([r,pages.get(r,''),v.get('Value'),m,o,note,l,x if not l else round(x,4),y if not l else round(y,4),angle,docs[fp[r]]['META']['META']['title'] if r in fp else ''])
print(collections.Counter(different));print('layers',collections.Counter(d[3] for d in pos.values()))
with open(out/'R2_风扇尺寸候选.json','w',encoding='utf8') as f:json.dump(dict(status='candidate-unverified / review only',units='mm',pcb='23c5256d99aa8861',origin='board lower-left bbox; top view; y up',cpu=[cx,cy],fan={'side':'BOTTOM','size':[15,15],'pitch':12,'airflow':'towards CPU'},ventDiameter=13.5,fixtureDiameter=1.7,fixtureCenters=[[round(g.centroid.x,4),round(g.centroid.y,4)] for g in mount],original_holes=[[round(g.centroid.x,4),round(g.centroid.y,4)] for g in holes]),f,indent=2)
D=ezdxf.new('R2010');D.units=4;M=D.modelspace();
for layer,c in [('OUTLINE',7),('MOUNT_EXIST',7),('VENT_PROPOSED',1),('FAN_PROPOSED',30),('CPU_PROJECTION',6),('TOP_BODY',4),('BOTTOM_BODY',3),('TOP_PADS',2),('BOTTOM_PADS',40),('TOP_REF',4),('BOTTOM_REF',3)]:D.layers.add(layer,color=c)
def dl(g,k):M.add_lwpolyline(list(g.exterior.coords)[:-1],close=True,dxfattribs={'layer':k})
dl(board,'OUTLINE');dl(cpu,'CPU_PROJECTION');dl(fan,'FAN_PROPOSED')
for g in holes:dl(g,'MOUNT_EXIST')
for g in mount+[vent]:M.add_circle((g.centroid.x,g.centroid.y),6.75 if g==vent else .85,dxfattribs={'layer':'VENT_PROPOSED'})
for r,g in geom.items():
 layer='TOP' if pos[r][3]=='T' else 'BOTTOM';dl(g,layer+'_BODY');
 for p in pads[r]:dl(p,layer+'_PADS')
 M.add_text(r,dxfattribs={'layer':layer+'_REF','height':.68}).set_placement((g.centroid.x,g.centroid.y),align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
D.saveas(out/'EasyDuck_R2.dxf');rd=ezdxf.readfile(out/'EasyDuck_R2.dxf');print('entities',len(rd.modelspace()),len(rd.audit().errors));assert len(rd.modelspace().query('CIRCLE'))==5
scale=25;W=4200;H=1980;im=Image.new('RGB',(W,H),'#f1f5f6');d=ImageDraw.Draw(im)
def txt(x,y,text,size,fill='#163545',anchor='lm',bold=False):d.text((x,y),text,font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size),fill=fill,anchor=anchor)
txt(100,96,'EasyDuck    /    MaixCAM Pro 扩展板',65,bold=True);txt(4090,96,'R2    双开关布局评审    ·    未布线    /    禁止投板',39,'#9b431e','rm',True)
txt(100,168,'板框 62.625 × 46.098 mm     ·     2026-12-11 工程快照     ·     88 个候选位号     ·     两面统一按顶视坐标，未镜像',36)
for idx,side in enumerate(['T','B']):
 ox=290+2080*idx;oy=1550
 def xy(x,y):return round(ox+x*scale),round(oy-y*scale)
 def draw(g,col,edge='',width=2):
  pts=[xy(x,y) for x,y in g.exterior.coords];d.polygon(pts,fill=col,outline=edge or None,width=width)
 txt(ox,190+70,['A    顶面投影   /   三路 TPS56A37','B    底面投影   /   PWR + FAN'][idx],43,bold=True)
 draw(board,'#113b40','#0d2b31',4)
 for h in holes:draw(h,'#f1f5f6','#b0c7ca',3)
 for r,g in geom.items():
  if pos[r][3]!=side:
   for p in ([] if through[r].is_empty else pads[r]):draw(p,'#9a8159','#d0b882',2)
   continue
  color='#2b6773' if r.startswith(('J','U','CN')) else '#376e62' if r.startswith(('R','C')) else '#364e63';draw(g,'#ae5123' if r in ['U7','SW1'] else color,'#b5dfd9',2)
  for p in pads[r]:draw(p,'#e1ad5f','#eed8a8',1)
  r={'U7':'U7  PWR','SW1':'SW1  FAN'}.get(r,r);x,y=xy(g.centroid.x,g.centroid.y);a0,b0,a1,b1=g.bounds;w=(a1-a0)*scale;h=(b1-b0)*scale;size=int(min(30,max(h,w)/(len(r)*.74+.55),min(w,h)*.62));vert=h>w*1.35
  font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',size);tw=math.ceil(font.getlength(r));tag=Image.new('RGBA',(tw+6,size+6),'#123440');ImageDraw.Draw(tag).text(((tw+6)/2,(size+6)/2),r,font=font,anchor='mm',fill='white');tag=tag.rotate(90,expand=True) if vert else tag;im.paste(tag,(x-tag.width//2,y-tag.height//2),tag)
 draw(fan,None,'#ffb465',4);draw(vent,'#f1f5f6','#ffa352',5);draw(cpu,'#dee7ee','#556f89',3)
 for p in mount:draw(p,'#f1f5f6','#ffad60',3)
 x,y=xy(cx,cy);txt(x,y-25,'SG2002',33,'#193648','mm',True);txt(x,y+21,'Ø13.5  风口',26,'#193648','mm');txt(x,y+64,'15 × 15',24,'#8e451d','mm');
 for i in range(0,61,10):
  x,y=xy(i,0);d.line((x,y+8,x,y+20),fill='#587282',width=2);txt(x,y+44,str(i),24,'#587282','mm')
 txt(ox+1580,oy+44,'mm',24,'#587282')
d.line((100,1660,4090,1660),fill='#bdd0d6',width=3);txt(100,1734,'散热结构候选',40,bold=True);txt(530,1734,'CPU 中心  (31.447, 13.472) mm     /     风口 Ø13.5     /     4 × Ø1.7，方形孔距 12 mm     /     橙色为拟新增结构，未写入工程',36)
txt(100,1840,'双开关',40,bold=True);txt(530,1840,'右侧 U7 / PWR 控制四路启停，上沿 SW1 / FAN 单独控制 CN15。风扇不占 GPIO。开关允许外伸，待实物核对镜像、插拔与净高。',35)
im.save(out/'EasyDuck_R2.png');print('png',Image.open(out/'EasyDuck_R2.png').size)
for k in ['J1','J2','J7','C24','C25','C26','CN15']:print(k,round(fan.distance(geom[k]),3))
print('min',min((g.distance(fan),r) for r,g in geom.items()),min((p.distance(board.boundary),r) for r,ps in pads.items() for p in ps));print('min pair', min((geom[r].distance(geom[s]) if pos[r][3]==pos[s][3] else min([geom[k].distance(through[m]) for k,m in [(r,s),(s,r)] if not through[m].is_empty] or [99]),r,s) for r,s in itertools.combinations(pos,2)))

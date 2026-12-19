"""Conservative height budgets, direct STEP volume checks, lead trial."""
from extract import *
os.environ["MPLCONFIGDIR"]=str(HERE/'_font_cache')
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle,FancyArrowPatch
from matplotlib import font_manager
available={f.name for f in font_manager.fontManager.ttflist}
plt.rcParams['font.sans-serif']=[f for f in ('Microsoft YaHei','SimHei','DengXian','DejaVu Sans')if f in available]
plt.rcParams['axes.unicode_minus']=False
d=read('parts.json');parts=d["parts"]
solids={k:read('solid_'+k+'.json') for k in ('60174','60173')}
assert all(v['parts_source']==d['sha256']for v in solids.values())
wires=read('wires.json')["wires"]
def report():
 ans={}
 with open("净空检查.csv","w",encoding="utf-8-sig",newline="")as f:
  writer=csv.writer(f)
  writer.writerow(["主板版本","扩展板位号","层","移位或新增","料号","高度预算_mm","旧装配包络间距_mm","旧装配实体相交对象与各交叠体积_mm3","试装间距_mm","试装实体相交对象与各交叠体积_mm3","最高障碍","备注"])
  for version,s in solids.items():
   stack=s["screen"];hits={}
   for r,m in sorted(parts.items()):
    row=[version,r,m["pos"][-1],int(m["moved"]),m["model"],m["h"]]
    if m["pos"][-1]==1:
     gap=15-m["h"]
     row+=["","",gap if m["h"]>0 else "", "", "支架承台面", "顶层焊线另查" if not m["h"] else "支架侧 15 mm 的半空间筛查，另查风扇和隔柱"]
    else:
     n=stack[r]
     if r not in ("J1","J2"):
      h=n["direct"]["common_mm3"];j=n["spacers"]["common_mm3"]
      row+=[n['direct']['budget'],str(h),n['spacers']['budget'],str(j),n['blocker'],"负值为包络相交，实体求交使用简化器件几何"]
      if h:hits[r]=h
      assert not j
     else:row+=["","","","",n['blocker'],"对接件需单查针长、接触行程与连接方式，跳过重叠评价"]
    writer.writerow(row)
   ans[version]=dict(step_hash=s["sha256"],direct_hits=hits,min_spacer=min((n["spacers"]["budget"],r)for r,n in stack.items()if r not in ('J1','J2')))
 print(ans)
 write('summary.json',ans)
def drawing():
 dark='#183349';teal='#007c78';red='#b64427';orange='#b66f0a';soft='#647787';bg='#f5f8fb'
 fig,(ax,bx)=plt.subplots(1,2,figsize=(14,7.3),gridspec_kw={'width_ratios':[1.02,1]},facecolor=bg)
 fig.subplots_adjust(left=.05,right=.967,bottom=.17,top=.81,wspace=.22)
 fig.text(.04,.917,'J4 右侧出线与主板叠装净空',fontsize=21,fontweight='bold',color=dark)
 fig.text(.04,.858,'根据原生焊盘及两版 STEP 复核    ·    坐标单位 mm    ·    装配假设见说明',fontsize=12,color=soft)
 for a0 in (ax,bx):
  a0.set_facecolor('white');a0.spines[:].set_visible(False);a0.tick_params(length=0,labelsize=9,colors=soft)
 ax.set_aspect('equal');ax.set_xlim(50,74.2);ax.set_ylim(23,42)
 ax.set_title('顶视局部图    /    XT60 在板背面',loc='left',fontsize=13,color=dark,pad=10)
 ax.axvspan(50,62.6246,facecolor='#e5f0f5');ax.axvline(62.6246,color=dark,lw=1)
 ax.add_patch(Rectangle((52.408,24.263),18.385,15.754,ec=soft,lw=1,fc='none',ls='--'))
 ax.text(68.3,40.45,"J6 底层外框",ha="center",fontsize=9,color=soft)
 for n,a0 in parts['J6']['pads'].items():
  x,y,t,v=a0
  ax.add_patch(Rectangle((x,y),t-x,v-y,fc='#a6b6c7',ec=soft,lw=.65))
  ax.text((x+t)/2,(y+v)/2,'J6.'+n,ha='center',va='center',fontsize=8,color=dark)
 for n,col,label in [('1',red,'+7V4_RIGHT'),('2',teal,'GND')]:
  x,y,t,v=parts['J4']['pads'][n]
  ax.add_patch(Rectangle((x,y),t-x,v-y,fc='#ffe1a2',ec=col,lw=1.25))
  z=wires['J4.'+n]['straight_projection']
  ax.add_patch(Rectangle((z[0],z[1]),z[2]-z[0],z[3]-z[1],ec='none',fc=col,alpha=.14))
  h=(v+y)/2
  ax.text((x+t)/2,h,'J4.'+n,ha='center',va='center',fontsize=9,color=col,fontweight="bold")
  ax.text(67.6,h+.33,label,ha='center',fontsize=9,color=col,fontweight="bold")
  ax.add_patch(FancyArrowPatch((62.96,h-.37),(72.9,h-.37),arrowstyle='-|>',mutation_scale=11,color=col,lw=1.2))
 ax.text(51,41.05,'两正极电压不同',fontsize=10,fontweight='bold',color=red)
 ax.text(51,25.6,'焊盘间最窄 1.02',fontsize=9,color=dark)
 ax.text(51,24.62,'板口距中心 3.20',fontsize=9,color=dark)
 ax.set_xlabel('扩展板 X    →    出线方向',color=soft,fontsize=9)
 bx.set_title('60174 主板    /    扩展板底面包络间距',loc='left',fontsize=13,color=dark,pad=10)
 rr=['C14','C24','RP1','L1','J6','C2','R27']
 bx.set_xlim(-13.1,24);bx.set_ylim(-.9,6.95);bx.axvline(0,lw=.8,color=soft)
 bx.set_yticks(range(7),rr[::-1]);bx.set_xticks([-10,-5,0,5,10,15,20]);bx.set_axisbelow(True);bx.grid(axis='x',color=soft,alpha=.14)
 for j,ref in enumerate(rr[::-1]):
  row=solids['60174']['screen'][ref]
  for key,o in [('direct',.17),('spacers',-.17)]:
   n=row[key]['budget'];color=teal if key=='spacers' else red if n<0 else orange
   bx.barh(j+o,n,height=.28,color=color)
   bx.text(n+(.36 if n>=0 else -.36),j+o,f'{n:.2f}',ha='left'if n>=0 else 'right',va='center',color=dark,fontsize=8.8)
 bx.text(-12.5,6.70,'旧间距（红色为负值）',color=red,fontsize=9)
 bx.text(6.1,6.70,'22 mm 隔柱试装',color=teal,fontsize=9)
 bx.set_xlabel('矩形包络保守估计，负值另做实体求交',color=soft,fontsize=9)
 fig.text(.04,.089,'示例用外径 3 mm 的线从两盘中心直出 18 mm。板背面净空不足，旧叠装不能直接沿用。',fontsize=11,color=dark)
 fig.text(.04,.045,'60173 另有 L1 相交风险，不能混用上图。未计焊锡、连接器对插、线弯折、活动件与制造公差。',fontsize=10,color=soft)
 fig.savefig('装配复核.png',dpi=132);plt.close(fig)
if __name__=='__main__':report();drawing()


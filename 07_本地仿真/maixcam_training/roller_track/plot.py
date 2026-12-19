import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
raw=np.load(here/'moving.npz')
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#152b46','axes.labelcolor':'#40516a','xtick.color':'#40516a','ytick.color':'#40516a'})
fig,axs=plt.subplots(1,3,figsize=(14,4.55))
fig.subplots_adjust(left=.055,right=.98,top=.75,bottom=.18,wspace=.26)
fig.text(.032,.90,'MaixCAM Duck    /    轮滑策略的三项闭环测试',size=18,weight='bold')
fig.text(.032,.825,'背装估算模型  ·  HD1910 参数  ·  前进指令 0.50  ·  动作缩放 0.8  ·  每种条件单次仿真，非实测',size=11,color='#51627c')
blue,red='#0369a1','#d25428'
for ax,title,unit in zip(axs,['01   航向目标在第 2 秒切换','02   直道视觉回正','03   第 3 秒开始收油'],['航向角 (°)','横向偏差 (cm)','收油后累计路程 (cm)']):
    ax.set_title(title,loc='left',size=12,weight='bold',pad=10)
    ax.set_xlabel('时间 (s)');ax.set_ylabel(unit);ax.grid(axis='y',color='#d9e2ec',lw=.8);ax.set_axisbelow(True)
for i,j,c,label in [(1,6,blue,'左'),(2,7,red,'右')]:
    a=raw[str(i)];axs[0].plot(a[:,0],a[:,4],color=c,lw=1.6,label=label+'转');axs[0].plot([2,6],[15 if i==1 else -15]*2,color=c,ls='--',lw=1)
    a=raw[str(j)];axs[1].plot(a[:,0],100*a[:,2],color=c,lw=1.7,label='初始'+label+'偏 5 cm')
for i,c,fr in [(3,blue,'0.0015'),(13,red,'0.0030')]:
    a=raw[str(i)][149:];d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a[:,1:3],axis=0),axis=1))]*100;axs[2].plot(a[:,0],d,color=c,lw=2,label='轮轴阻力 '+fr)
for ax in axs[:2]:
    ax.axhline(0,color='#8796ab',lw=.8);ax.set_xlim(0,6);ax.legend(loc='lower left',ncol=2,fontsize=8,frameon=False)
axs[0].set_ylim(-39,36);axs[1].set_ylim(-12,12);axs[2].set_xlim(3,6);axs[2].set_ylim(-1,28);axs[2].legend(loc='lower right',frameon=False,fontsize=9)
fig.text(.03,.025,'前两图轮轴阻力为 0.0015 N·m。虚线为 ±15° 目标；视觉使用理想稳像相机与 40 cm 宽合成白色道路。',size=9,color='#51627c')
fig.savefig(here/'response.png',dpi=122)

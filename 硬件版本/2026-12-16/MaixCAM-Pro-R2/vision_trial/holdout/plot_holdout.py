"""Chart of all eight preregistered trials. Consumes score records only."""
from pathlib import Path
import sys,json,math
from functools import lru_cache
from frozen_run import HERE, q
from PIL import Image,ImageDraw,ImageFont

scale=2
W,H=1740,1100
bg='#eff3f7'
im=Image.new('RGB',(W*scale,H*scale),bg)
d=ImageDraw.Draw(im)
navy='#183448'
muted='#526b7a'
blue='#285ca9'
green='#007767'
bad='#b33a1d'
track='#e9eff4'
@lru_cache
def font(n,bold):
    return ImageFont.truetype('msyhbd.ttc' if bold else 'msyh.ttc',size=n*scale)
def label(x,y,s,n=21,bold=False,col=navy,anchor='lm'):
    d.text((round(scale*x),round(scale*y)),s,anchor=anchor,font=font(n,bold),fill=col)
def box(x,y,w,h,c,r=0):
    d.rounded_rectangle((round(x*scale),round(y*scale),round((x+w)*scale),round((y+h)*scale)),radius=r*scale,fill=c)
def chart(rows,filename):
    limit=max(6.,math.ceil(2*max((r.get(k) or 0) for r in rows for k in ['peak_mm','postpeak_mm']))*.5)
    passed=sum(r['approved'] for r in rows)
    samples=sum(r.get('samples',0) for r in rows)
    label(56,55,'双形态视觉巡线与停车   /   独立留出验证',39,True)
    label(56,109,f'4 组配对随机种子     ·     5 ms 原生物理步     ·     {samples:,} 个采样点     ·     不含开发数据',22,col=muted)
    label(1669,61,f'{passed} / {len(rows)} 组通过',33,True,green if passed==len(rows) else bad,'rm')
    label(1669,109,'红线为 5 mm 上限',21,False,bad,'rm')
    for offset,(form,name,color) in enumerate([('walk','步行',blue),('roll','轮滑',green)]):
        data=[r for r in rows if r['form']==form]
        y=157+390*offset
        box(48,y,1643,363,'white',21)
        label(82,y+45,name,29,True,color)
        label(181,y+46,'走完全圈 %d / %d'%(sum(r['complete'] for r in data),len(data)),20,True)
        for left,s in ((390,'全程横向峰值 (mm)'),(836,'过线后半径峰值 (mm)')):
            label(left,y+45,s,21,True)
            label(left,y+83,'0',16,col=muted)
            label(left+297,y+83,f'{limit:g}',16,col=muted,anchor='rm')
            label(left+297*5/limit,y+83,'5',16,True,bad,'mm')
        for left,s in ((82,'种子'),(235,'过线 (s)'),(1267,'终点 (mm)'),(1416,'峰速 (mm/s)'),(1575,'结果')):
            label(left,y+84,s,18,True,muted)
        for k,r in enumerate(data):
            yy=y+129+59*k
            label(82,yy,str(r['seed']),21,True)
            def number(k):return '—' if r.get(k) is None else f'{r[k]:.3f}'
            label(235,yy,number('crossing5_s'))
            for left,key in ((390,'peak_mm'),(836,'postpeak_mm')):
                value=r.get(key)
                box(left,yy-8,297,16,track,7)
                if value is not None:
                    box(left,yy-8,297*value/limit,16,color if value<=5. else bad,7)
                label(left+315,yy,number(key),22,True,bad if (value or 0)>5. else color)
            label(1267,yy,number('final_mm'))
            label(1416,yy,number('last4_mm_s'),col=navy if (r.get('last4_mm_s') or 0)<5 else bad)
            passed=r['approved']
            label(1575,yy,'通过' if passed else '未通过',21,True,green if passed else bad)
        for left in [390,836]:
            box(left+297*5/limit-1,y+102,2,232,bad)
    label(55,957,'按首次 5 ms 正向过线点起算停车半径。峰速为末 4 秒内的平面速度最大值，须小于 5 mm/s。',21)
    label(55,1001,'原 FT 赛道与动力模型，10 Hz RGB 经 JPEG 82 编解码，惯性与头部关节读数加噪。14 轴 75 Hz 整数指令延迟 5 或 10 ms。',21,col=muted)
    label(55,1046,'两种形态使用相同的四个种子。参数已预先冻结。固定场地仿真结果，未连接实体设备。',21,col=muted)
    im.resize((W,H),Image.Resampling.LANCZOS).save(filename)
if __name__=='__main__':
    s=json.loads((HERE/'summary.json').read_text(encoding='utf8'))
    chart(s['rows'],HERE/'独立留出验证.png')

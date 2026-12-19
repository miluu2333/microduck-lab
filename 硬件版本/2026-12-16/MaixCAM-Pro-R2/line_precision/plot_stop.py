"""Render a plot directly from the raw 200 Hz datasets, without a smoothing filter."""
from bench import *
from PIL import Image,ImageFont,ImageDraw
from functools import lru_cache
N=2
im=Image.new("RGB",(1800*N,1120*N),"#f3f6f8")
g=ImageDraw.Draw(im)
ink='#152f43'
muted='#506878'
teal='#007f77'
blue='#2c62aa'
rust='#bc5040'

@lru_cache
def font(size,bold):
    return ImageFont.truetype('msyhbd.ttc' if bold else 'msyh.ttc',size*N)

def write(x,y,label,size=20,color=ink,bold=False,anchor='la'):
    g.text((round(x*N),round(y*N)),str(label),color,font(size,bold),anchor=anchor)

def rect(x,y,w,h,c,r=0):
    g.rounded_rectangle((round(x*N),round(y*N),round((x+w)*N),round((y+h)*N)),r*N,fill=c)

def line(x,y,xx,yy,c,width=1):
    g.line((round(x*N),round(y*N),round(xx*N),round(yy*N)),c,width=round(width*N))

def panel(kind,form,x,y):
    stock=kind=='camera'
    key=('camera_'+form if stock else 'tests/standard_'+form+'_exact')
    d=np.load(HERE/(key+'.npz'))
    m=json.loads((HERE/(key+'.json')).read_text(encoding='utf8'))
    if stock:t,xx,e=d['txyz'][:,0],d['txyz'][:,1],d['error_mm']
    else:t,xx,e=d['trace'][:m['lap_samples'],[0,1,4]].T
    limit=150 if stock else 6
    color=blue if form=='walk' else teal
    peak=np.argmax(abs(e))
    tag='步行' if form=='walk' else '轮滑'
    rect(x,y,837,361,'#ffffff',16)
    rect(x+25,y+26,5,29,color,2)
    write(x+43,y+20,tag,26,color,True)
    write(x+137,y+24,'最大 %.2f mm     RMS %.2f mm     用时 %.2f s'%(abs(e[peak]),np.sqrt(np.mean(e**2)),t[-1]),22,ink,True)
    left,right,cy=x+84,x+805,y+193
    X=left+(right-left)*(t/t[-1])
    Y=cy-e*111/limit
    spans=np.where(np.diff(np.r_[0,(abs(xx)>H).astype(int),0]))[0].reshape(-1,2)
    for i,j in spans:
        rect(X[i],cy-111,max(.15,X[j-1]-X[i]),222,'#ecf2f6')
    for a in [-limit,0,limit]:
        yr=cy-a*111/limit
        write(left-13,yr,('%+d'%a if a else '0'),17,muted,anchor='rm')
        line(left,yr,right,yr,'#c0d0d8' if a else '#8ca9b9')
    for a in (-5,5):
        yr=cy-a*111/limit
        for z in range(left,right-7,12):line(z,yr,z+7,yr,'#c76753',1.2)
    for a in np.linspace(0,1,5):
        write(left+(right-left)*a,cy+135,'%.1f s'%(a*t[-1]),16,muted,anchor='mm')
    g.line(list(zip(np.rint(X*N).astype(int).tolist(),np.rint(Y*N).astype(int).tolist())),color,width=N)
    g.ellipse(((X[peak]-5)*N,(Y[peak]-5)*N,(X[peak]+5)*N,(Y[peak]+5)*N),fill=rust)

write(52,34,'FT 双形态巡线  ·  原赛道全圈误差',41,ink,True)
write(55,102,'原赛道 7.318 m   /   躯干基准点至中心线的有符号距离（mm）   /   每 5 ms 一点',23,muted)
rect(1220,75,29,20,'#dde8ef',2)
write(1260,70,'弯道',19,muted)
line(1365,85,1402,85,rust,2)
write(1415,70,'±5 mm',19,muted)
rect(1550,78,13,13,rust,7)
write(1576,70,'绝对峰值',19,muted)
for row,(kind,label,hint) in enumerate([('camera','原 Pilot 相机闭环','仿真 RGB 反馈   /   纵轴 ±150 mm'),('exact','测量闭环关节控制','无噪声测量   /   纵轴 ±6 mm')]):
    y=158+row*433
    write(53,y,label,25,ink,True)
    write(350,y+4,hint,20,muted)
    panel(kind,'walk',51,y+46)
    panel(kind,'roll',910,y+46)
write(54,1046,'图中各面板按本次实际过线时刻展开，包含起步和步态摆动。原始逐步数据用于计算峰值和 RMS。',20,ink)
write(54,1080,'下排用仿真位置、速度与姿态估计，按测量值收步，真值计圈独立于控制。两组速度不同，均未在真机验证。',19,muted)
im.resize((1800,1120),Image.Resampling.LANCZOS).save(HERE/'测量闭环全圈.png')

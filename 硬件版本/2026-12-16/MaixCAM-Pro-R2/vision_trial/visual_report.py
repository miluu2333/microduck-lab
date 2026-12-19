"""Build an offline chart using unmodified frames and every raw score sample."""
from common import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache

S=2
CANVAS=(1700,1120)
im=Image.new('RGB',tuple(S*i for i in CANVAS),'#f0f4f7')
g=ImageDraw.Draw(im)
ink='#193347'; slate='#526976'; blue='#2763ad'; green='#047f73'; orange='#c35033'

@lru_cache
def font(size,bold):
    return ImageFont.truetype('msyhbd.ttc' if bold else 'msyh.ttc',size*S)
def text(x,y,label,size=20,c=ink,bold=False,anchor='la'):
    g.text((round(x*S),round(y*S)),label,font=font(size,bold),fill=c,anchor=anchor)
def box(x,y,w,h,c,r=0):
    g.rounded_rectangle((round(x*S),round(y*S),round((x+w)*S),round((y+h)*S)),r*S,fill=c)
def line(x,y,X,Y,c=ink,w=1):
    g.line((round(x*S),round(y*S),round(X*S),round(Y*S)),fill=c,width=round(w*S))
def curve(x,y,c,w=1):
    g.line(list(zip(np.rint(x*S).astype(int).tolist(),np.rint(y*S).astype(int).tolist())),fill=c,width=round(w*S))

def panel(key,y,images):
    d=np.load(HERE/(key+'.npz'))
    m=json.loads((HERE/(key+'.json')).read_text(encoding='utf8'))
    tr=d['trace']
    t,x=tr[:,0],tr[:,1]
    error=tr[:,4]
    walk=m['form']=='walk'
    c=blue if walk else green
    box(50,y,1600,380,'white',20)
    text(83,y+26,'步行' if walk else '轮滑',29,c,True)
    text(185,y+32,'成功定位 %d / %d 帧'%(m['located'],m['processed']),20,ink,True)
    peak=np.argmax(abs(error))
    snapped=int(np.argmin(abs(d['frame_step']*.005-t[peak])))
    frame=d['rgb'][snapped]
    images.append((frame,(83,y+83)))
    text(83,y+339,('解码 RGB  ·  %.2f s' if 'jpeg' in key else 'RGB 原帧  ·  %.2f s')%(d['frame_step'][snapped]*.005),17,slate)
    text(474,y+31,'最大横偏  %.3f mm'%m['max_mm'],23,c,True)
    text(765,y+31,'全圈 RMS  %.3f mm'%m['lap_rms_mm'],22,ink,True)
    text(1060,y+31,'过线  %.2f s'%m['lap_seconds'],22,ink,True)
    text(1300,y+31,'停车半径峰值  %.3f mm'%m['stop_peak_mm'],22,ink,True)
    left,right,cy=493,1612,y+207
    limit=6
    height=112
    X=left+(right-left)*t/t[-1]
    Y=cy-error*height/limit
    spans=np.where(np.diff(np.r_[0,(abs(x)>arena.HALF).astype(int),0]))[0].reshape(-1,2)
    for i,j in spans:
        box(X[i],cy-height,max(.2,X[j-1]-X[i]),2*height,'#edf3f7')
    for val in [-6,0,6]:
        yy=cy-val*height/limit
        text(left-10,yy,('%+d'%val if val else '0'),18,slate,False,'rm')
        line(left,yy,right,yy,'#c3d0d8' if val else '#8ca6b1')
    for val in (-5,5):
        yy=cy-val*height/limit
        for i in range(left,right-4,13):line(i,yy,i+7,yy,orange,1)
    for f in np.linspace(0,1,6):
        text(left+(right-left)*f,cy+height+24,'%.1f s'%(t[-1]*f),17,slate,False,'mm')
    curve(X,Y,c)
    px,py=X[peak],Y[peak]
    box(px-5,py-5,10,10,orange,5)
    t1=np.searchsorted(t,m['lap_seconds'])
    line(X[t1],cy-height,X[t1],cy+height,'#b99b64',1.45)

def render(keys=('fast_walk','fast_roll'),filename='视觉闭环全圈.png'):
    queue=keys[0].startswith('queue_')
    stress='fusion_jpeg' in keys[0]
    title='视觉巡线  ·  压缩、惯性噪声与指令延迟' if stress else ('视觉巡线  ·  75 Hz 整数指令与延迟队列' if queue else 'RGB 像素闭环  ·  双形态巡线至停车')
    text(54,31,title,39,ink,True)
    text(55,98,'原 FT 动力模型    /    原赛道 7.318 m    /    320 × 240 RGB 10 Hz    /    陀螺仪、加速度计与关节角',22,slate)
    box(1130,52,26,17,'#d3e0e8',2)
    text(1168,46,'弯道',18,slate)
    line(1250,61,1282,61,orange,2)
    text(1293,46,'±5 mm',18,slate)
    line(1402,61,1433,61,'#b99b64',2)
    text(1443,46,'过线',18,slate)
    box(1530,56,11,11,orange,6)
    text(1552,46,'峰值',18,slate)
    images=[]
    for key,y in zip(keys,(158,562)):panel(key,y,images)
    text(55,977,'右图为躯干原始横偏（mm），每 5 ms 一点，包含起步、摆动、弯道与收步，底色为弯道位置。',21,ink)
    text(55,1018,'左图为最接近峰值时刻的一张存档相机帧。停车半径从过线点统计至结束。相机成像和惯性传感器均来自仿真。',20,slate)
    note='14 轴按 4096 格取整，模拟每包延迟 5 或 10 ms，种子 914。使用理想惯性测量，未连接设备。' if queue else '已知赛道与地砖几何，使用固定相机高度和理想惯性测量。本图不代表实机精度。'
    if stress:note='JPEG 质量 82，惯性与关节测量加噪，75 Hz 指令按 4096 格取整，延迟 5 或 10 ms。种子 914，未做真机验证。'
    text(55,1059,note,20,slate)
    page=im.resize(CANVAS,Image.Resampling.LANCZOS)
    for frame,position in images:page.paste(Image.fromarray(frame),position)
    page.save(HERE/filename)

if __name__=='__main__':
    if 'stress' in sys.argv:render(('queue_walkhip2_mix6_914_fusion_jpeg_walk','queue_mean_mix6_914_fusion_jpeg_roll'),'视觉联合验证.png')
    elif 'queue' in sys.argv:render(('queue_walkhip2_mix6_914_walk','queue_mean_mix6_914_roll'),'视觉与整数队列.png')
    else:render()

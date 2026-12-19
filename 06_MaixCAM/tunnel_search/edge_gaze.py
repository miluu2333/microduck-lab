"""Bounded camera-only reframe. A bright component is never a marker ID."""
import cv2,numpy as np

def corner_trim(corners,shape):
    """Pitch/yaw increments from decoded corners; never a station decision."""
    h,w=shape[:2]
    points=np.asarray(corners,dtype=float)
    if points.shape!=(4,2) or not np.isfinite(points).all():return None
    lo,hi=points.min(axis=0),points.max(axis=0)
    if min(lo[0],lo[1],w-1-hi[0],h-1-hi[1])>=6:return None
    dx,dy=(lo+hi-[w-1,h-1])/2
    return float(np.clip(.17*dy,-3.,3.)),float(np.clip(-.12*dx,-2.,2.))

def reframe(rgb,neck,pitch,yaw):
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);h,w=g.shape
    _,_,stats,_=cv2.connectedComponentsWithStats((g>180).astype(np.uint8));options=[]
    for x,y,bw,bh,a in stats[1:]:
        if a<.07*w*h or min(bw,bh)<.25*h or a>.8*bw*bh:continue
        options.append((int(a),int(x),int(y),int(bw),int(bh)))
    if not options:return None
    a,x,y,bw,bh=max(options);u=x+(bw-1)/2;v=y+(bh-1)/2
    if x==0:u-=.15*bw
    if x+bw==w:u+=.15*bw
    if y==0:v-=.15*bh
    if y+bh==h:v+=.15*bh
    dyaw=np.clip(((w-1)/2-u)*.19,-9,9);dp=np.clip((v-(h-1)/2)*.24,-9,9)
    return dict(box=[x,y,bw,bh],pixels=a,yaw=float(np.clip(yaw+dyaw,-26,26)),pitch=float(np.clip(pitch+dp,-55,-28)),neck=neck)

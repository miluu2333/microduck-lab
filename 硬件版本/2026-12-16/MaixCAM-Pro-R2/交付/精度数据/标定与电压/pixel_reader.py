"""Known-camera inverse perspective and geometric registration of original RGB frames.

Inputs are pixels, an optical-axis calibration and the previous visual estimate.
No MuJoCo, controller, depth image, pose metadata, or replay data are consumed.
"""
from __future__ import annotations
import math
import numpy as np
# Portable copy, camera and track constants inlined from arena.py.
HEIGHT=.32
RADIUS,HALF,TRACK_WIDTH=.84,.51,.128
RGB_H,RGB_W=240,320
CX,CY=159.5,119.5
FX=160/math.tan(math.radians(41))

GRID=.50
SEAM_HALF=.0035

def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))

class FrameError(ValueError):
    pass

def features(rgb,tilt,max_range=1.85,codec=False):
    if rgb.shape!=(RGB_H,RGB_W,3) or rgb.dtype!=np.uint8:
        raise FrameError('Expected a calibrated 320 x 240 RGB888 frame')
    cf,sf=math.cos(tilt),math.sin(tilt)
    v=(CY-np.arange(RGB_H))/FX
    down=-sf-v*cf
    z=HEIGHT/np.maximum(.01,down)
    ok=(down>0)&(z<max_range)
    if not ok.any():raise FrameError('No floor')
    first=int(ok.argmax())
    blue=rgb[first:,:,2]
    # Match dark vs lighter floor material using the renderer's calibrated
    # falloff. Unknown wall/background pixels are rejected.
    light=np.maximum(.45,1.-.105*z[first:,None])
    dark=np.abs(blue+.5-64*light)<=.56
    seam=np.abs(blue+.5-88*light)<=.56
    bright=(rgb[first:,:,0]>200)&(rgb[first:,:,1]>200)&(blue>165)
    if codec:
        # JPEG changes the original 8-bit codes, particularly on tile seams.
        band=rgb[first:,:,:].astype(np.float32)
        grey=(.299*band[:,:,0]+.587*band[:,:,1]+.114*band[:,:,2])/.878
        ratio=(grey+.5)/light
        dark=(ratio>=52)&(ratio<75)
        seam=(ratio>=75)&(ratio<=95)
        bright=(band[:,:,0]>178)&(band[:,:,1]>173)&(band[:,:,2]>136)
    valid=dark|seam|bright
    def edges(horizontal):
        s0,s1=((np.s_[:,:-1],np.s_[:,1:]) if horizontal else (np.s_[:-1,:],np.s_[1:,:]))
        keep=valid[s0]&valid[s1]&((bright[s0]!=bright[s1])|(seam[s0]!=seam[s1]))
        iy,ix=np.where(keep)
        lane=bright[s0][keep]|bright[s1][keep]
        direction=np.where(dark[s0][keep],-1.,1.)  # +1 when exiting a light tile joint
        def back_project(i,j):
            depth=z[i+first]
            return depth*(cf-sf*v[i+first]),depth*(CX-j)/FX
        f1,l1=back_project(iy,ix)
        f2,l2=back_project(iy+(not horizontal),ix+horizontal)
        return np.array([(f1+f2)*.5,(l1+l2)*.5,(f2-f1)*direction,(l2-l1)*direction,lane])
    h,vv=edges(True),edges(False)
    f,l,df,dl,lane=np.concatenate((h,vv),axis=1)
    return f,l,df,dl,lane.astype(bool)

def locate(rgb,pan,tilt,prior,*,lane=True,grid=True,iterations=5,codec=False,tilt_prior=None):
    f,l,df,dl,is_lane=features(rgb,tilt,codec=codec)
    if not grid or not lane:
        keep=is_lane if lane else ~is_lane
        f,l,df,dl,is_lane=(v[keep] for v in (f,l,df,dl,is_lane))
    if len(f)<60:raise FrameError('Too few visible edges')
    x,y,yaw=prior
    p=yaw+pan
    theta=0.
    roi=~is_lane
    for it in range(iterations):
        c,s=math.cos(p),math.sin(p)
        rx,ry=c*f-s*l,s*f+c*l
        dx,dy=c*df-s*dl,s*df+c*dl
        wx,wy=x+rx,y+ry
        ex=wx-GRID*np.rint(wx/GRID)-np.copysign(SEAM_HALF,dx)
        ey=wy-GRID*np.rint(wy/GRID)-np.copysign(SEAM_HALF,dy)
        first=np.abs(ex)<np.abs(ey)
        nx=first.astype(np.float64)
        ny=1.-nx
        res=np.where(first,ex,ey)
        u=wx[is_lane]
        tx=u-np.clip(u,-HALF,HALF)
        ty=wy[is_lane]-RADIUS
        radius=np.maximum(.02,np.hypot(tx,ty))
        nx[is_lane]=tx/radius
        ny[is_lane]=ty/radius
        res[is_lane]=radius-RADIUS-np.copysign(.5*TRACK_WIDTH,radius-RADIUS)
        # Uniform pixel quantization projected onto each contour normal.
        width=np.abs(nx*dx+ny*dy)
        sigma=.00030+width*.34
        scale=(.018,.007,.002,.0006,.00025)[min(4,it)]
        # Reject near-tangential transitions or features with implausible association.
        good=(width>.00016)&(np.abs(res)<4.0*(sigma+scale))
        w=good/(sigma**2+scale**2+res**2*.5)
        if tilt_prior:
            jt=HEIGHT*(c*nx+s*ny)+f*(rx*nx+ry*ny)/HEIGHT
            J=np.vstack((nx,ny,ny*rx-nx*ry,jt))
        else:
            J=np.vstack((nx,ny,ny*rx-nx*ry))
        A=(J*w)@J.T
        if np.count_nonzero(good)<35 or np.linalg.cond(A)>5.e5:
            raise FrameError('Degenerate image geometry')
        rhs=J@(w*res)
        if tilt_prior:
            # Correlated adjacent rows lower the effective sample count.
            precision=30./tilt_prior**2
            A[3,3]+=precision
            rhs[3]+=precision*theta
        step=-np.linalg.solve(A,rhs)
        if tilt_prior:
            q=np.clip(theta+step[3],-.009,.009)-theta
            theta+=q
            l=l+q*l*f/HEIGHT
            f=f+q*(HEIGHT+f*f/HEIGHT)
        x+=step[0]
        y+=step[1]
        p+=step[2]
    info=(int(np.sum(good&is_lane)),int(np.sum(good&roi)),float(np.sqrt(np.average(res*res,weights=w))))
    return (float(x),float(y),wrap(p-pan)),info


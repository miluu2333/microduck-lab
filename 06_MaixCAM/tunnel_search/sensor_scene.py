"""Physical T maze with ceiling fiducials, target plaques and collidable walls.
The scene builder knows placement. The RGB reader receives pixels only.
"""
import math
import cv2
import mujoco as mj
import numpy as np
from physical_body import ROOT
from physical_field import POI
DICTIONARY=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
IDS={0:'S',1:'J1',2:'A',3:'B'}
PORTS={'N':0.,'E':-math.pi/2,'S':math.pi,'W':math.pi/2}

def decode_sign(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    candidates=set();decoder=cv2.aruco.ArucoDetector(DICTIONARY)
    for scale in (1,2):
        _,ids,_=decoder.detectMarkers(gray if scale==1 else cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR))
        if ids is not None:
            if len(ids)!=1:return None
            candidates.add(int(ids.ravel()[0]))
    return IDS.get(candidates.pop()) if len(candidates)==1 else None

def build(target='B',hidden=None,obstacle=False,dark=False,west_delta=0.,east_delta=0.,branch_barrier=False):
    spec=mj.MjSpec.from_file(str(ROOT/'scene_maixcam.xml'));world=spec.worldbody
    def box(name,xyz,size,color,solid=False):
        world.add_geom(name=name,type=mj.mjtGeom.mjGEOM_BOX,pos=xyz,size=size,rgba=[*color,1],contype=int(solid),conaffinity=int(solid),group=0)
    def wall(name,x1,y1,x2,y2):box(name,[(x1+x2)/2,(y1+y2)/2,.22],[abs(x2-x1)/2+.012,abs(y2-y1)/2+.012,.22],[.47,.52,.56],True)
    if not all(math.isfinite(v) and -.35<=v<=.35 for v in (west_delta,east_delta)):raise ValueError('layout delta outside benchmark range')
    for i,coords in enumerate([(-.38,-.37,.83,-.37),(-.38,.37,.83,.37),(-.38,-.37,-.38,.37),(.83,.37,.83,1.66),(.83,-1.46,.83,-.37),(1.57,-1.46,1.57,1.66),(.83,1.66,1.57,1.66),(.83,-1.46,1.57,-1.46)]):wall('wall'+str(i),*(v+(west_delta if v==1.66 else -east_delta if v==-1.46 else 0) if j%2 else v for j,v in enumerate(coords)))
    if obstacle:wall('barrier',.64,-.36,.64,.36)
    if branch_barrier:box('branch_barrier',[1.2,-.53,.042],[.35,.012,.042],[.5,.4,.32],True)
    for ident,key in IDS.items():
        if key==hidden:continue
        x,y=POI[key];y+=west_delta if key=='A' else -east_delta if key=='B' else 0;cell=.027;pat=cv2.aruco.generateImageMarker(DICTIONARY,ident,6)
        box('plate'+key,[x,y,.55],[4*cell,4*cell,.002],[1,1,1]);
        for r,c in np.argwhere(pat==0):box(f'tag{ident}_{r}_{c}',[x+(c-2.5)*cell,y+(r-2.5)*cell,.546],[cell/2+.00001,cell/2+.00001,.001],[.015]*3)
    if target in ('A','B'):
        y=1.644+west_delta if target=='A' else -1.444-east_delta;box('red_plaque',[1.2,y,.19],[.05,.002,.05],[.88,.025,.02])
    world.add_camera(name='rig',pos=[0,0,.25],fovy=76)
    m=spec.compile();m.geom_size[m.geom('floor').id,:2]=[4.,4.]  # finite render extent; contact plane remains infinite
    m.geom_group[m.geom_bodyid!=0]=4  # virtual external rig: remove self geometry from render ONLY
    if dark:
        m.light_diffuse[:]=0;m.light_ambient[:]=0;m.light_specular[:]=0;m.vis.headlight.active=0
    return m

class Rig:
    """Ideal stabilized, yaw-indexed observation rig; not head-servo/IMU validation."""
    def __init__(self,m,d):
        self.m,self.d=m,d;self.renderer=mj.Renderer(m,height=144,width=192);self.opts=mj.MjvOption();self.opts.geomgroup[4]=0;self.cam=m.camera('rig').id
    def image(self,x,y,z,yaw=0.,pitch=0.,up=False,depth=False):
        if up:axes=np.array([[math.cos(yaw),math.sin(yaw),0],[math.sin(yaw),-math.cos(yaw),0],[0,0,-1.]])
        else:
            h=np.array([math.cos(yaw),math.sin(yaw),0]);right=np.array([h[1],-h[0],0]);view=h*math.cos(pitch)-np.array([0,0,math.sin(pitch)]);axes=np.stack((right,np.cross(right,view),-view),axis=1)
        q=np.empty(4);mj.mju_mat2Quat(q,axes.ravel());self.m.cam_quat[self.cam]=q;self.m.cam_pos[self.cam]=[x,y,z];mj.mj_camlight(self.m,self.d)
        self.renderer.update_scene(self.d,camera=self.cam,scene_option=self.opts)
        if depth:self.renderer.enable_depth_rendering()
        try:return self.renderer.render().copy()
        finally:self.renderer.disable_depth_rendering()
    def close(self):self.renderer.close()

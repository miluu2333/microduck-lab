"""Mounted optics bench: independent camera extrinsic hypotheses, with visual meshes.
Static base clamp; swept joint positions follow a speed-limited kinematic fixture,
NOT measured servo response or balance. No robot is contacted.
"""
import argparse,json,math
from pathlib import Path
import cv2,numpy as np,mujoco as mj
from physical_body import ROOT
from sensor_scene import build,IDS,DICTIONARY
from search import red_center
from depth_frame import assess,Calibration

JOINTS=('neck_pitch','head_pitch','head_yaw','head_roll')
def mounted_tag(rgb,*,close_view=False,extra_scale=False):
    """Return one consistent marker and its corners in original pixel units."""
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    detector=cv2.aruco.ArucoDetector(DICTIONARY);seen={}
    scales=(2.,1.,.5,.35) if close_view else (2.,1.,.5)
    for scale in scales+((3.,) if extra_scale else ()):
        frame=gray if scale==1 else cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA if scale==.5 else cv2.INTER_LINEAR)
        corners,ids,_=detector.detectMarkers(frame)
        if ids is None:continue
        if len(ids)!=1:return None,None
        seen.setdefault(int(ids.ravel()[0]),(corners[0].reshape(-1,2)+.5)/scale-.5)
    if len(seen)!=1:return None,None
    code,pts=next(iter(seen.items()));return IDS.get(code),pts

class Bench:
    def __init__(self,target,front=True,dark=False,*,obstacle=False,branch_barrier=False,east_delta=0.):
        self.m=m=build(target=target,dark=dark,obstacle=obstacle,branch_barrier=branch_barrier,east_delta=east_delta);self.d=d=mj.MjData(m);mj.mj_resetDataKeyframe(m,d,0);mj.mj_forward(m,d);self.cam=m.camera('head_camera').id
        ref=mj.MjModel.from_xml_path(str(ROOT/'scene_maixcam.xml'))
        # sensor_scene groups robot visuals/colliders together for its oracle. Restore
        # original visual/collision groups per body, independent of world geom count.
        for b in range(1,m.nbody):
            dst=np.where(m.geom_bodyid==b)[0];src=np.where(ref.geom_bodyid==b)[0];assert len(dst)==len(src) and np.array_equal(m.geom_type[dst],ref.geom_type[src]);m.geom_group[dst]=ref.geom_group[src]
        if front:
            # Optical right=-Y, up=+Z, backward=-X in neutral world at STAND.
            orientation=np.array([[0,0,-1],[-1,0,0],[0,1,0.]])
            local=d.body(int(m.cam_bodyid[self.cam])).xmat.reshape(3,3).T@orientation
            q=np.empty(4);mj.mju_mat2Quat(q,local.ravel());m.cam_quat[self.cam]=q
        self.renderer=mj.Renderer(m,height=144,width=192);self.opt=mj.MjvOption();self.opt.geomgroup[:]=[1,1,1,0,0,0];self.opt.sitegroup[:]=0
        self.addr=np.array([m.joint(n).qposadr[0] for n in JOINTS]);self.limits=np.array([m.joint(n).range for n in JOINTS]);self.base=d.qpos.copy();self.elapsed=0.;self.station(0,0,0)
    def station(self,x,y,yaw):
        self.d.qpos[:]=self.base;self.d.qpos[:2]=[x,y];self.d.qpos[3:7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)];self.elapsed=0.;mj.mj_forward(self.m,self.d)
    def slew(self,deg):
        target=np.deg2rad(deg);q=self.d.qpos[self.addr].copy()
        if np.any((target<self.limits[:,0])|(target>self.limits[:,1])):raise ValueError('joint request outside XML limits')
        ticks=max(1,math.ceil(max(abs(target-q))/math.radians(90)/.02));start=q.copy()
        for i in range(1,ticks+1):
            self.d.qpos[self.addr]=start+(target-start)*i/ticks;mj.mj_forward(self.m,self.d)
        self.elapsed+=(ticks+3)*.02;return (ticks+3)*.02
    def capture(self,*,extra_scale=False):
        r=self.renderer;r.update_scene(self.d,camera=self.cam,scene_option=self.opt);im=r.render().copy();r.enable_depth_rendering();depth=r.render().copy();r.disable_depth_rendering();r.enable_segmentation_rendering();seg=r.render().copy();r.disable_segmentation_rendering()
        geom=(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM)) & (seg[:,:,0]>=0);self_mask=np.zeros(geom.shape,bool);self_mask[geom]=self.m.geom_bodyid[seg[:,:,0][geom]]!=0
        mat=self.d.cam_xmat[self.cam].reshape(3,3);v=-mat[:,2];pitch=math.asin(float(np.clip(-v[2],-1,1)));h=float(self.d.cam_xpos[self.cam,2]);f=72/math.tan(math.radians(self.m.cam_fovy[self.cam]/2));roll=math.atan2(mat[2,0],mat[2,1]);rg=assess((1000*depth[::2,::2]).tolist(),Calibration(f/2,f/2,95.5/2,71.5/2,h,pitch),1,0).state() if abs(roll)<.08 else 'unknown'
        decoded,pts=mounted_tag(im,close_view=True,extra_scale=extra_scale);near=None
        if decoded is not None:
            size=abs(cv2.contourArea(pts))/(144*192);offset=np.linalg.norm((pts.mean(axis=0)-[95.5,71.5])/[192,144]);
            if -pitch>math.radians(65) and size>.12 and offset<.30:near=decoded
        return im,dict(near_sign=near,sign=decoded,red=red_center(im.tobytes(),192,144) is not None,clearance=rg,self_pixels_pct=round(100*self_mask.mean(),2),yaw=round(math.degrees(math.atan2(v[1],v[0])),1),pitch_up=round(-math.degrees(pitch),1),height_m=round(h,3))
    def close(self):self.renderer.close()

def run(out):
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for case,front,target,dark in [('xml',False,'B',False),('forward',True,'B',False),('no_target',True,None,False),('dark',True,'B',True)]:
        b=Bench(target,front,dark)
        try:
            for station,x,y,az in [('S',0.,0.,0.),('B',1.2,-1.1,-math.pi/2)]:
                b.station(x,y,az)
                for name,cmd in [('ahead',[20,20,0,0]),('distant_test',[-40,-48,0,0]),('up',[20,-68,0,0]),('down',[-20,25,0,0]),('left',[20,20,90,0]),('right',[20,20,-90,0]),('return',[20,20,0,0])]:
                    sec=b.slew(cmd);im,r=b.capture();fn=f'{case}_{station}_{name}.png';cv2.imencode('.png',cv2.cvtColor(im,cv2.COLOR_RGB2BGR))[1].tofile(str(out/fn));rows.append(dict(case=case,station=station,view=name,file=fn,joints_deg=cmd,slew_s=round(sec,2),elapsed_s=round(b.elapsed,2),**r))
        finally:b.close()
    (out/'views.json').write_text(json.dumps(rows,indent=2));return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=run(a.out);print([(r['view'],r['sign'],r['red'],r['clearance'],r['yaw'],r['pitch_up'],r['self_pixels_pct']) for r in rows if r['case']=='forward' and r['station']=='B'])

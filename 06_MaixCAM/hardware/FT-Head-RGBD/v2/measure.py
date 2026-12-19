"""Reproject original pixel landmarks to the MaixCAM Pro corner-hole plane.
The model only gives a first approximation for off-plane objects."""
from extract import *
import cv2
import re
a=Path('../..')/'EasyDuck_MaixCAM_Pro'/'MaixCAM-Pro-60174-mechanics-mm.dxf'
s=a.read_text()
p=np.array(re.findall(r'MOUNT_HOLES\s+100\s+AcDbCircle\s+10\s+(\S+)\s+20\s+(\S+)\s+30\s+0\s+40\s+(\S+)',s),float)
w,h=np.ptp(p,axis=0)[:2]
goal=np.float32([[0,0],[w,0],[0,h],[w,h]])
def meas(anc,pts):
 H=cv2.getPerspectiveTransform(np.float32(anc),goal)
 pp=cv2.perspectiveTransform(np.float32([list(pts.values())]).reshape(1,-1,2),H)[0]
 m=np.linalg.norm(pp[1::2]-pp[::2],axis=1)
 return dict(corners=anc,pixel_pairs=pts,rectified_mm={k:round(float(a),3) for k,a in zip(pts,m)},pitch_normalized_mm={k:round(float(a*12.7/m[0]),3) for k,a in zip(pts,m)})
cam=meas([[154.5,67.4],[558.7,66.8],[156.5,357.6],[558.7,357.3]],dict(pin5=[[427,337],[517,337]],mount=[[286,217],[431,215]],seat_w=[[295,154],[416,155]],seat_h=[[297,153],[297,274]],rim=[[306,217],[415,217]]))
tof=meas([[228,174],[1024,157],[154,705],[1058,705]],dict(pin5=[[765,684],[976,682]],top_w=[[724,172],[1010,170]],bottom_w=[[715,586],[1030,584]],mount=[[744,175],[981,174]],upper_h=[[866,172],[871,584]],approx_stack_h=[[867,171],[870,701]],mount_to_rx=[[867,174],[869,312]],mount_to_header=[[867,174],[870,662]]))
# MaixCAM2 picture, separate rough check without perspective correction.
secondary={k:round(v*12.7/80,2) for k,v in dict(width=129,mount=108,stack_h=240,mount_to_header=211).items()}
result=dict(anchor_mm=[w,h],pitch_span=12.7,source=['https://wiki.sipeed.com/hardware/assets/maixcam/maixcam_pro_io.png','https://wiki.sipeed.com/hardware/assets/maixcam/pmod_tof100.jpg','https://wiki.sipeed.com/hardware/assets/maixcam/pmod_tof100_maixcam2.jpg'],cam=cam,tof=tof,secondary=secondary)
print(cam['pitch_normalized_mm'],tof['pitch_normalized_mm'],secondary)
Path('measure.json').write_text(json.dumps(result,indent=2))

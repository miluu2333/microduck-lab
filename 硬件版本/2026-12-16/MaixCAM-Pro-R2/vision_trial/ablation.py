"""Offline matched experiments over the exact same FT model.

Negative controls modify only sensor samples on their way into the estimator.
No changes to the simulated body, track or score.
"""
from common import *
import visual_run as driver
from pixels import FrameError,locate

def trial(form,case,profile='standard',seed=914,limit=660.,*,factory=driver.VisionLap,tag_override=None):
    reference_camera=driver.camera
    original_inertial=driver.Vision.inertial_step
    original_read=driver.Vision.read
    seed=int(seed)
    ng=np.random.default_rng(seed)
    options={}
    noisy=case.startswith('inertial') or case.startswith('fusion')
    if case.startswith('fusion'):
        options=dict(alpha=.63,beta=1.8,gamma=1.75)
        if case=='fusion2':options=dict(alpha=.8,beta=3.15,gamma=3.)
        if case in ('fusion3','fusion_jpeg'):options=dict(alpha=.60,beta=1.30,gamma=.65,tilt_prior=.0018)
        if case=='fusion_jpeg':options['codec']=True
    period=20
    image_idx=-1
    def camera(b):
        nonlocal image_idx
        image_idx+=1
        a=reference_camera(b)
        if case=='loss' and image_idx%47==17:
            return np.zeros_like(a)
        if case=='persistent' and image_idx>=17:
            return np.zeros_like(a)
        if case in ('jpeg','jpeg_fit','fusion_jpeg'):
            return cv2.imdecode(np.frombuffer(arena.jpg(a,quality=82),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1].copy()
        if case=='black':
            return np.zeros_like(a)
        if case=='shift':
            return cv2.warpAffine(a,np.float32([[1,0,1],[0,1,0]]),(a.shape[1],a.shape[0]),borderMode=cv2.BORDER_REPLICATE)
        return a
    def advance(self,gyro,accel):
        if noisy:
            sigma=.006 if case=='inertial2' else .003
            gyro=gyro+ng.standard_normal(3)*sigma
            accel=accel+ng.standard_normal(3)*.02
        return original_inertial(self,gyro,accel)
    def observe(self,t,*,fresh_gyro=None,head=None,rgb=None):
        if noisy:
            if fresh_gyro is not None:fresh_gyro=fresh_gyro+ng.standard_normal(3)*.003
            if head is not None:head=head+ng.standard_normal(4)*.0005
        return original_read(self,t,fresh_gyro=fresh_gyro,head=head,rgb=rgb)
    if case=='jpeg_fit':options=dict(codec=True,alpha=.35,beta=.05)
    if case in ('lane','grid'):options['profile']=case
    if case=='5hz':period=40
    if case=='12.5hz':period=16
    driver.camera=camera
    driver.Vision.inertial_step=advance
    driver.Vision.read=observe
    try:
        suffix='' if seed==914 else '_seed'+str(seed)
        return driver.simulate(form,tag_override or (case+suffix+'_'+profile),profile=profile,period=period,vision_options=options,limit=limit,factory=factory)
    finally:
        driver.camera=reference_camera
        driver.Vision.inertial_step=original_inertial
        driver.Vision.read=original_read
if __name__=='__main__':
    trial(*sys.argv[1:])


"""Offline fit of the delivered synthetic calibration board. NumPy and OpenCV."""
from pathlib import Path
import math,json,numpy as np,cv2
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent/'光学'
F=RGB_F=320/(2*math.tan(math.radians(41)))
V0=119.5
DIST=(.49,.98,.68)
YS=np.linspace(.315,-.315,11)
ZS=np.linspace(.55,.09,9)
MARKS=np.array([(Y,Z) for Z in ZS for Y in YS])
# 11 x 9 white spots on a vertical board. Level ground/fixture is the z=0 datum.
# Supply a stand-alone 8-bit grey reference containing known levels.
LEVELS=np.arange(24,216,2,dtype=float)
class NotReady(ValueError):pass

def radiometry(im,gain):
    lut=np.clip(np.rint(np.arange(256)*gain),0,255).astype(np.uint8)
    return cv2.LUT(im,lut)
def card_read(img):
    q=img[56:184,64:256].reshape(8,16,12,16,3)[:,3:-3,:,3:-3,:]
    levels=np.median(q,axis=(1,3)).reshape(-1,3)
    unsat=(levels.min(axis=1)>10)&(levels.max(axis=1)<247)&(LEVELS>=42)
    if int(sum(unsat))<45:raise NotReady('grey range')
    vals=levels[unsat]
    ref=LEVELS[unsat]
    gains=ref@vals/(ref@ref)
    if np.ptp(gains)>.018:raise NotReady('channel mismatch')
    gain=float(np.mean(gains))
    if not .60<=gain<=1.31:raise NotReady('gain range')
    resid=vals-gain*ref[:,None]
    if np.sqrt(np.mean(resid**2))>1.2 or np.max(abs(resid))>3.:raise NotReady('nonlinear grey response')
    return gain
def centers(img):
    a=img[:,:,1].astype(float)
    n,lab,stats,peaks=cv2.connectedComponentsWithStats((a>65).astype(np.uint8),8)
    pts=[]
    if n-1!=len(MARKS):raise NotReady('dot count')
    for x,y in peaks[1:]:
        i,j=round(y),round(x)
        if i<5 or j<5 or i>234 or j>314:raise NotReady('outside')
        patch=a[i-4:i+5,j-4:j+5]
        yy,xx=np.mgrid[i-4:i+5,j-4:j+5]
        w=np.maximum(0.,patch-14.)
        if w.sum()<380:raise NotReady('dim dot')
        pts.append([float(np.sum(w*xx)/w.sum()),float(np.sum(w*yy)/w.sum())])
    pts=np.asarray(pts)
    order=np.argsort(pts[:,1]).reshape(len(ZS),len(YS))
    return np.concatenate([pts[g[np.argsort(pts[g,0])]] for g in order])
def model(distance,guess):
    cx,pitch,h=guess
    vertical=MARKS[:,1]-h
    r=vertical/distance
    depth=(math.cos(pitch)+r*math.sin(pitch))*distance
    return np.column_stack([cx-F*MARKS[:,0]/depth,V0-F*np.tan(np.arctan(r)-pitch)])
def fit(initial,distances,points):
    guess=np.array(initial,float)
    def predict(g):return np.concatenate([model(d,g) for d in distances]).ravel()
    obs=np.concatenate(points).ravel()
    for _ in range(7):
        pred=predict(guess)
        J=np.column_stack([(predict(guess+v*1e-6)-pred)*1e6 for v in np.eye(3)])
        delta=np.linalg.lstsq(J,obs-pred,rcond=None)[0]
        guess+=delta
        if np.linalg.norm(delta)<1.e-10:break
    errors=(obs-predict(guess)).reshape(-1,2)
    return guess,errors
def calibrate(initial,card,boards):
    """No calibration truth, pose, or task RGB supplied."""
    gain=card_read(card)
    dots=[centers(radiometry(img,1./gain)) for img in boards]
    params,err=fit(initial,DIST[:2],dots[:2])
    check=dots[2]-model(DIST[2],params)
    rms=float(np.sqrt(np.mean(err**2)))
    cv_rms=float(np.sqrt(np.mean(check**2)))
    if rms>.08 or cv_rms>.08 or abs(check).max()>.25:raise NotReady('fixture residual')
    if np.max(abs(check.mean(axis=0)))>.05:raise NotReady('fixture mean error')
    return params,gain,rms,cv_rms

if __name__=='__main__':
    with np.load(ROOT/'dynamic_fixture_only.npz',allow_pickle=False) as f:
        pose,gain,rms,hold=calibrate((161.5,math.radians(.1),.321),f['card'],f['boards'])
    stored=json.loads((ROOT/'dynamic_estimated.json').read_text(encoding='utf8'))
    predicted=[*pose,gain,rms,hold]
    ref=[stored[k] for k in ['cx','tilt','height','meter','fit_rms_px','hold_rms_px']]
    np.testing.assert_allclose(predicted,ref,rtol=0.,atol=1e-7)
    print('Board replay OK. cx %.7f px, pitch %.7f deg, height %.7f mm, gain %.7f, check RMS %.6f px'%
          (pose[0],math.degrees(pose[1]),pose[2]*1000,gain,hold))

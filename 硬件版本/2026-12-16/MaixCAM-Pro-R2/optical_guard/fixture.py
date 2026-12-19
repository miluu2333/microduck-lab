"""Bench-only optical calibration. The estimator takes sensor images and an installation guess.
No archived task observations or true poses are used here. Geometry is in metres.
"""
from check import *
# Assumptions independent of fitted cx, camera height and mounting pitch.
# Treat the camera's f and vertical principal point as separately known.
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

def board_image(distance,actual,seed):
    """Ideal synthetic perspective of a surveyed light-dot board, sensor PSF + JPEG."""
    center,mount_pitch,lens_height=actual
    arr=np.full((240,320),12.,dtype=np.float64)
    for lateral,altitude in MARKS:
        z=altitude-lens_height
        depth=math.cos(mount_pitch)*distance+math.sin(mount_pitch)*z
        vertical=math.cos(mount_pitch)*z-math.sin(mount_pitch)*distance
        row=V0-F*vertical/depth
        col=center-F*lateral/depth
        # 3.5 mm RMS luminous radius, 0.88 px blur; sample at pixel centres.
        variance=(F*.0035/depth)**2+.88**2
        j,i=round(col),round(row)
        yy,xx=np.mgrid[i-6:i+7,j-6:j+7]
        assert i>6 and j>6 and i+6<240 and j+6<320
        arr[i-6:i+7,j-6:j+7]+=175*np.exp(-((xx-col)**2+(yy-row)**2)/(2*variance))
    arr+=np.random.default_rng(seed).normal(0,.65,size=arr.shape)
    return np.repeat(np.clip(np.rint(arr),0,255).astype(np.uint8)[:,:,None],3,axis=2)
def card_image():
    ramp=LEVELS.reshape(8,12)
    arr=np.zeros((240,320),np.uint8)
    arr[56:184,64:256]=np.repeat(np.repeat(ramp,16,axis=1),16,axis=0).astype(np.uint8)
    return np.repeat(arr[:,:,None],3,axis=2)
def capture(im,gain):
    dec=cv2.imdecode(np.frombuffer(arena.jpg(im,quality=82),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
    return radiometry(dec,gain)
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
def scenario(actual,guess,gain,seed):
    captured=[capture(board_image(d,actual,seed+i),gain) for i,d in enumerate(DIST)]
    card=capture(card_image(),gain)
    return calibrate(guess,card,captured)

def validation():
    rng=np.random.default_rng(44981)
    scores=[]
    # Hidden-camera challenge. Calibration gets only the rendered images and guess.
    for j in range(48):
        true=(rng.uniform(157,162),math.radians(rng.uniform(-.3,.3)),rng.uniform(.317,.323))
        init=(159.5,0.,.32)
        g=rng.uniform(.65,1.25)
        try:
            est,meter,rms,hold=scenario(true,init,g,300+4*j)
        except NotReady as e:
            scores.append(dict(index=j,accepted=False,reason=str(e)))
            continue
        scores.append(dict(index=j,accepted=True,reason='',cx=float(est[0]-true[0]),tilt_deg=math.degrees(est[1]-true[1]),
                   height_mm=1000*(est[2]-true[2]),gain_ratio_pct=100*(meter/g-1),fit_rms_px=rms,hold_rms_px=hold))
    output('board_validation.csv',scores)
    good=[r for r in scores if r['accepted']]
    print('board valid',len(good),len(scores),'rejections',{r['reason'] for r in scores if not r['accepted']})
    if good:print('max errors',{k:max(abs(r[k]) for r in good) for k in ['cx','tilt_deg','height_mm','gain_ratio_pct','fit_rms_px','hold_rms_px']})
    # Ensure fixture failures are visible to the startup gate.
    actual=(159.5,0.,.32)
    frames=[capture(board_image(d,actual,901+i),1.) for i,d in enumerate(DIST)]
    control=capture(card_image(),1.)
    fails={}
    for mode in ('missing_dot','bad_third_pose','black','green','nonlinear'):
        boards=[v.copy() for v in frames];card=control.copy()
        if mode=='missing_dot':boards[0][100:140,140:180]=0
        if mode=='bad_third_pose':boards[2]=np.roll(boards[2],1,axis=0)
        if mode=='black':card[:]=0
        if mode=='green':card[:,:,1]=radiometry(card[:,:,1],1.1)
        if mode=='nonlinear':card=np.uint8(np.rint((card/255.)**1.4*255))
        try:
            calibrate((158.,.002,.322),card,boards)
            fails[mode]='accepted'
        except NotReady as err:fails[mode]=str(err)
    print(fails)
    (HOME/'board_negatives.json').write_text(json.dumps(fails,indent=2),encoding='utf8')
if __name__=='__main__':validation()

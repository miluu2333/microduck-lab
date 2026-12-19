"""Static, forward-facing grid test on MaixCAM. Never open the RGB/display pipeline."""
import sys,time,json
import numpy as np
from mapping import Mapper
from pathlib import Path
def run(mode):
    real=mode=='tof'
    assert mode in ('tof','fixture')
    if real:
        from maix import ext_dev,sys as ms
        assert ms.device_id()=='maixcam_pro'
        t=ext_dev.tof100
        dev=t.Tof100(4,t.Resolution.RES_100x100,ext_dev.cmap.Cmap.JET,40,1000)
        time.sleep(.8)
    m=Mapper()
    depth=[]
    rows=[]
    n=0
    for i in range(24):
        start=time.monotonic()
        raw=dev.matrix() if real else np.full((100,100),1200,np.uint16)
        if np.shape(raw)!=(100,100):
            n+=1
            if n>=5:break
            time.sleep(.08)
            continue
        arr=np.asarray(raw,dtype=np.uint16)
        valid=(arr>=200)&(arr<=2500)
        depth.append(arr)
        accepted=False
        if valid.sum()>=100:
            accepted=m.update(np.where(valid,arr,0).astype(np.uint16),0.,0.,0.)
        rows.append((start,int(valid.sum()),int(arr[50,50]),bool(accepted)))
    original=m.odds.copy()
    for value in (0,65535):
        assert not m.update(np.full((100,100),value,np.uint16),0,0,0)
        assert np.array_equal(original,m.odds)
    info=dict(source=mode,missing=n,accepted=m.frames,reads=rows,invalid_frozen=True,
              pose="fixed origin, level, not calibrated",observed=int(np.count_nonzero(m.odds)))
    print(json.dumps(info),flush=True)
    if depth:np.save(mode+'_raw.npy',np.stack(depth))
    if m.frames:
        Path(mode+'_grid.json').write_text(json.dumps(dict(quality=info,map=m.snapshot()),ensure_ascii=False))
if __name__=='__main__':run(sys.argv[1])

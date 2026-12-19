"""Pixel estimator accuracy against held-out poses from previous raw traces."""
from common import *
from pixels import locate,FrameError
import csv

def compare(form,n=450,truncate=None):
    a=np.load(OLD/'tests'/('standard_'+form+'_exact.npz'))['trace']
    sel=np.linspace(0,len(a)-1,n).round().astype(int)
    rng=np.random.default_rng(1249)
    rows=[]
    started=time.perf_counter()
    for i in sel:
        t,x,y,z,e,r,p,yaw,*_=a[i]
        pan=rng.uniform(-.01,.01)
        tilt=-p+rng.uniform(-.02,.02)
        im=arena.camera(x,y,yaw,pan,tilt)
        prior=(x,y,yaw)+rng.standard_normal(3)*np.array([.004,.004,.006])
        try:
            (xx,yy,yyaw),info=locate(im,pan,tilt,prior)
        except FrameError:
            rows.append([t,e,1,999,999,999,999,999,0,0,0]);continue
        diff=np.array([xx-x,yy-y])
        u,h=projection(x,y)
        out=diff@[math.sin(h),-math.cos(h)]
        along=diff@[math.cos(h),math.sin(h)]
        rows.append([t,e,0,1000*(xx-x),1000*(yy-y),1000*out,1000*along,math.degrees(wrap(yyaw-yaw)),*info])
    print(form,'mean ms',1000*(time.perf_counter()-started)/n)
    a=np.array(rows)
    print('count bad',np.sum(a[:,2]),np.sum(np.abs(a[:,5])>1.5))
    print('p50/90/99/100 abs err')
    print(np.percentile(abs(a[:,3:]),[50,90,99,100],axis=0).round(4))
    with (HERE/('pixel_sanity_'+form+'.csv')).open('w',newline='') as fp:
        wr=csv.writer(fp)
        wr.writerow(('t','prior_track_mm','bad','dx_mm','dy_mm','cross_mm','along_mm','yaw_deg','lane_edges','grid_edges','residual_m'))
        wr.writerows(rows)
if __name__=='__main__':
    for f in ['walk','roll']:compare(f)


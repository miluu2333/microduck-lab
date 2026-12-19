"""Inspect signed tracking error and heading near each development peak."""
from control import np
from pathlib import Path
from precision_lap import projection,wrap
import sys


def inspect(file,verbose=False):
    with np.load(file) as ar:t=ar['trace']
    i=np.argmax(abs(t[:,4]))
    for k in range(max(0,i-900),min(i+901,len(t)),100) if verbose else [i]:
        row=t[k]
        time,x,y,z,err,roll,pitch,yaw,vx,vy,d=row
        s,a=projection(x,y)
        sl=slice(max(0,k-18),min(k+18,len(t)))
        avg=np.mean(t[sl,4])
        h=np.mean([wrap(projection(r[1],r[2])[1]-r[7]) for r in t[sl]])
        print(file.stem,'%5.1f'%time,'signed',round(err,2),'avg',round(avg,2),'arc',round(s,2),
              'h',round(h,3),'ctl',round(1.5*(h+avg*.05)+.055,3),'roll',round(roll,3))


if __name__=='__main__':
    for f in sorted(Path('tune').glob('*.npz')):
        if not sys.argv[1:] or any(token in f.stem for token in sys.argv[1:]):inspect(f,bool(sys.argv[1:]))

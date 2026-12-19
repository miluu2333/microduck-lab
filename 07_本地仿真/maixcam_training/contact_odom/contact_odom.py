"""Read-only stdin JSONL estimator. No motor interfaces; SI units, body->world WXYZ."""
import json,sys,math
from pathlib import Path
import numpy as np

class Odometry:
    def __init__(self):
        geom=json.loads(Path(__file__).with_name('geometry.json').read_text());self.legs=[]
        for leg in geom.values():
            chain=[]
            for name,p,r,(x,y,z) in leg['chain']:
                k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
                chain.append((name,np.array(p),np.array(r),k,k@k))
            self.legs.append((chain,np.array(leg['points'])))
        self.xy=np.zeros(2);self.anchor=None;self.t=None;self.pending=None;self.path=0.

    def update(self,t,q,quat_wxyz):
        if not math.isfinite(t) or (self.t is not None and t<=self.t):raise ValueError('invalid timestamp')
        quat=np.asarray(quat_wxyz,dtype=float);n=np.linalg.norm(quat)
        if quat.shape!=(4,) or not .9<n<1.1:raise ValueError('need unit quaternion')
        w,x,y,z=quat/n;R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        feet=[]
        for chain,pts in self.legs:
            r=R;p=np.zeros(3)
            for name,v,r0,k,kk in chain:
                a=q[name]
                if not math.isfinite(a):raise ValueError('invalid '+name)
                p=p+r@v;r=r@r0@(np.eye(3)+math.sin(a)*k+(1-math.cos(a))*kk)
            feet.append(pts@r.T+p)
        f=np.vstack(feet);low=int(f[:,2].argmin());status='estimate'
        if self.anchor is None or t-self.t>.1:
            self.anchor=low;self.anchor_xy=self.xy+f[low,:2];self.pending=None;status='anchor'
        xy=self.anchor_xy-f[self.anchor,:2]
        if f[low,2]<f[self.anchor,2]-.01:
            if self.pending is not None and low//16==self.pending[0] and t-self.pending[1]>=.019:
                self.anchor=low;self.anchor_xy=xy+f[low,:2];self.pending=None;status='switch'
            elif self.pending is None or low//16!=self.pending[0]:self.pending=(low//16,t)
        else:self.pending=None
        self.path+=float(np.linalg.norm(xy-self.xy));self.xy=xy;self.t=t
        return dict(t=t,x_m=xy[0],y_m=xy[1],z_m=-f[self.anchor,2],yaw_rad=math.atan2(R[1,0],R[0,0]),path_xy_m=self.path,support=('left','right')[self.anchor//16],status=status)

if __name__=='__main__':
    o=Odometry()
    for line in sys.stdin:
        try: result=o.update(**json.loads(line))
        except (ValueError,TypeError,KeyError) as e: o.anchor=None; result=dict(status='invalid',error=str(e))
        print(json.dumps(result),flush=True)

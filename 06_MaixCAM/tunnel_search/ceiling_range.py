"""Range to a square mounted on a horizontal ceiling. All inputs are body-local."""
import numpy as np

def plane_center(corners,K,optical_to_body,camera_origin,up,side=.162):
    p=np.asarray(corners,dtype=float);uv=np.column_stack([p,np.ones(4)]);rays=(optical_to_body@np.linalg.solve(K,uv.T)).T
    z=rays@up
    if not np.all(np.isfinite(z)) or np.min(z)<=.25:return None
    unit=rays/z[:,None];pairs=[(0,1),(1,2),(2,3),(3,0),(0,2),(1,3)]
    lengths=np.array([np.linalg.norm(unit[i]-unit[j]) for i,j in pairs]);expected=side*np.array([1.,1.,1.,1.,2**.5,2**.5]);height=(lengths@expected)/(lengths@lengths)
    if np.max(abs(lengths*height/expected-1))>.035:return None
    return camera_origin+height*unit.mean(axis=0)

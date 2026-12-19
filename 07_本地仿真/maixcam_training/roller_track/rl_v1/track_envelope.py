import numpy as np,json
from pathlib import Path
root=Path(__file__).resolve().parent
r=np.load(root/'../../unity_track/unity_track0_lap.npz')['route'].astype(float)
r=np.vstack([r,r[0]])
s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(r[:,:2],axis=0),axis=1))]
x=np.linspace(0,s[-1],2500,endpoint=False)
p=np.stack([np.interp(x,s,q) for q in r.T],1)
# Estimate local curvature at a physical scale, not the original raster spacing.
a=p[:,:2]-np.roll(p[:,:2],12,axis=0); b=np.roll(a,-12,axis=0)
k=2*abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])/np.maximum(1e-8,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)*np.linalg.norm(a+b,axis=1))
out={'length_m':s[-1],'target_seconds':s[-1]/2,'approx_only':'point mass, centerline curvature, no acceleration or terrain limits; not a lap result','rows':[]}
for mu in [.18,.22,.30,.45,.6]:
 v=np.sqrt(9.81*mu/np.maximum(k,1.e-6))
 out['rows'].append(dict(mu=mu,fraction_limited_below_2=float((v<2).mean()),average_with_3mps_cap=1/(1/np.minimum(3,v)).mean()))
print(out); (root/'track_envelope.json').write_text(json.dumps(out,indent=2))


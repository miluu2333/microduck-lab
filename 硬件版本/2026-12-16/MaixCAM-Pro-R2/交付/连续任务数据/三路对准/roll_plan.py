"""Candidate search for the 7.4 V simulated wheel form. Uses relative predictions only.
All offsets, waypoints and lookahead actions are evaluated on private cloned predictors."""
import math,numpy as np
import fine_return as f
base=f.choose
def project(b,pm,origin,p):
 c=f._forecast(b,pm)
 recent=[];peak=0.
 for i in range(p.n+p.rest):
  z=f.advance(c,p,i)
  if z['fallen']or z['contact']or c.d.xmat[c.base,8]<.88:return None
  r=f.distance(z,origin)
  if r>.175:return None
  peak=max(peak,r);recent.append(r)
 if abs(z['vx'])>.025:return None
 x,y=f._residual(z,origin)
 return r,x,y,max(recent[-10:]),peak
def arcs(x,y,level):
 # Finite command lengths are important because of the neutral band of the roller policy.
 n=int(23+abs(x)*(400 if x>0 else 290))
 d=math.hypot(x,y);s=1 if x>0 else -1;l=1 if y>0 else -1
 v=.19 if s>0 else -.108
 for dv in (0,-.15,.15,-.34,.34,-.55,.55):
  for t in [n,n+3,n-3,n+6,n-6]:
   yield f.Pulse(max(10,min(90,t)),v,l*dv,rest=50)
 if d<.030 or level:
  for t in [24,27,30,33,36,39,42,45]:
   for v in [.14,-.08,.24,-.15]:
    for w in [0.,.24*l,-.24*l]:yield f.Pulse(t,v,w,rest=50)
  if level:
   for w in [-.54,-.38,.38,.54]:
    for t in [12,17,22,27,32,37]:
     yield f.Pulse(t,0.,w,rest=44)
def enhanced(b,pm,origin,seed,level=0,abort=None):
 if b.form!='roll':return base(b,pm,origin,seed,level,abort)
 s=b.state();x,y=f._residual(s,origin);d=math.hypot(x,y);seen=set()
 # For a large cross-track goal allow one in-place turn that buys alignment,
 # even if immediate radius rises slightly. Check predicted clearance on every tick.
 if d>.017 and abs(y)>.46*d and level<2:
  candidates=[]
  for direction in (1 if y>0 else -1,-1 if y>0 else 1):
   for n in (17,30,43,56,68,78,86,94,103,116,128,142):
    p=f.Pulse(n,0.,direction*.6,rest=48);seen.add(p)
    q=project(b,pm,origin,p)
    if q is None:continue
    r,a,h,tail,peak=q
    if peak>min(.158,max(.058,d*1.75))or r>max(.050,d*1.52):continue
    merit=.88*abs(h)+.12*r+max(0.,-a)*.085+.03*abs(peak-d)
    candidates.append((merit,p,r,a,h))
    if a>0 and abs(h)<.0025:break
   if candidates and min(v[0]for v in candidates)<.27*d:break
  if candidates:
   merit,p,r,a,h=min(candidates,key=lambda q:q[0])
   if abs(h)<.45*abs(y)and merit<.72*d:
    return p,r,len(seen)
 p,score,cnt=base(b,pm,origin,seed,level,abort)
 if score<=.00245 or (score<.26*d and d>.024):return p,score,cnt+len(seen)
 for pulse in arcs(x,y,level):
  if abort is not None and abort.is_set():return None,math.inf,cnt+len(seen)
  if pulse in seen:continue
  seen.add(pulse)
  q=project(b,pm,origin,pulse)
  if q is None:continue
  r,a,h,tail,peak=q
  cost=.5*(r+tail)+.1*max(0.,peak-d-.009)
  if cost<score: p=pulse;score=cost
  if score<.0023 or (d>.035 and score<.14*d):break
 return p,score,cnt+len(seen)
f.choose=enhanced


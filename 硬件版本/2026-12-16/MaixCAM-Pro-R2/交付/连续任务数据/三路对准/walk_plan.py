"""Slow walk docking on the FT model: pre-align the trunk before going forward.
Uses only the measured residual, model forecasts and existing simulation safety checks."""
import math
import roll_plan as roll
from roll_plan import f,project
old=f.choose
def turnarc(x,y,d):
 sign=1 if y>=0 else -1
 phi=math.atan2(abs(y),x)
 ideal=round(min(73,max(14,phi/.012)))
 tested=set()
 for n in (ideal,ideal-8,ideal+8,72,64,56,48,40,32,24,16,8):
  if n<=0 or n>80 or n in tested:continue
  tested.add(n)
  for w in (.6,.43,.29):
   yield f.Pulse(n,0.,sign*w,rest=48)
def gait_options(x,y):
 sign=1 if y>=0 else -1
 if x>.002:
  for v in (.16,.09,.215):
   n=max(4,min(42,int(x*(320 if v==.16 else 470 if v==.09 else 250)+2)))
   for k in [n,n-2,n+2,n+5]:
    for w in (0.,.25*sign,.54*sign,-.22*sign):
     yield f.Pulse(max(3,k),v,w,rest=44)
 for a in (.15,-.15,.27,-.27):
  for q in ('axis','shift','roll','stride','split','tuck','knee','foot','yaw','tripod','hip'):
   yield f.Pulse(14,kind=q,gain=a,rest=44)
def steer(b,pm,origin,seed,level=0,abort=None):
 if b.form!='walk':return old(b,pm,origin,seed,level,abort)
 s=b.state();x,y=f._residual(s,origin);d=math.hypot(x,y)
 seen=set()
 # The walk policy has no reverse or lateral drive. Do not step past a lateral goal.
 if d>.012 and (abs(y)>.45*d or x<0)and level<=2:
  phi=abs(math.atan2(y,x))
  options=[]
  for p in turnarc(x,y,d):
   if abort is not None and abort.is_set():return None,math.inf,len(seen)
   q=project(b,pm,origin,p);seen.add(p)
   if q is None:continue
   r,a,h,tail,peak=q
   if peak>min(.150,max(.042,d*1.4))or r>max(.03,d*1.25):continue
   delta=phi-abs(math.atan2(h,a))
   cost=abs(h)+.12*r+.05*tail+max(0.,-a)+.03*max(0.,peak-d)
   if a>0 and abs(h)<.55*abs(y)and delta>.15:
    options.append((cost,p,r))
    if abs(h)<.0025 and a>.004:break
   elif x<0 and delta>.32 and r<=d*1.1:
    options.append((cost+.6*d,p,r))
  if options:
   cost,p,r=min(options,key=lambda a:a[0])
   return p,r,len(seen)
 best,score,n=old(b,pm,origin,seed,level,abort)
 if score<.0025 or d>.013 and score<.55*d:return best,score,n+len(seen)
 for a in gait_options(x,y):
  if abort is not None and abort.is_set():return None,math.inf,n+len(seen)
  if a in seen:continue
  seen.add(a);q=project(b,pm,origin,a)
  if q is None:continue
  r,rx,ry,tail,peak=q
  cost=.55*r+.45*tail+.08*max(0.,peak-d-.012)
  if cost<score:best=a;score=cost
  if score<=.00235:break
 return best,score,n+len(seen)
f.choose=steer


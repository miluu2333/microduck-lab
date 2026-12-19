from trial4 import *
sys.path.insert(0,str(r2/'packing/deps'))
from ortools.sat.python import cp_model
import time
def shapeinfo(r,l,d):
 g,v=rect(r,d,l)
 s=tuple(round(b,6) for b in g.bounds)
 return (s,sh.union_all(v).bounds if th(r) else None,np.array(v[next(i for i,m in enumerate(a[r]['pads'])if m['padNumber']=='1')].centroid.coords[0]))
def currentbox(r):
 g=gg[r]
 return g.bounds,sh.union_all(pads[r]).bounds if th(r)else None
def packs(variables,seconds=10,avoid='',acc=20,fixed_both=False,saveas='',verbose=1,relax=.0):
 model=cp_model.CpModel();v={};score=[];vol=[]
 def ceil(z):return math.ceil(z*acc-.000001)
 def floor(z):return math.floor(z*acc+.000001)
 def q(z):return round(z*acc)
 def neg(f):return f.Not()
 def needz(ts):
  no=[x for x in ts if x!=None]
  return no
 def out(x,y,lx,hx,ly,hy,ifs,domain):
  lo,hi,bo,to=domain
  if hi<=lx or lo>=hx or to<=ly or bo>=hy:return
  opts=[]
  for ok,e in ((lo<=lx,x<=lx),(hi>=hx,x>=hx),(bo<=ly,y<=ly),(to>=hy,y>=hy)):
   if ok:
    z=model.NewBoolVar('')
    model.Add(e).OnlyEnforceIf(z)
    opts.append(z)
  model.AddBoolOr(opts+[neg(t) for t in ifs])
 def forbid(x,y,b,s,gap,ifs,domain):
  if b and s:
   out(x,y,floor(s[0]-b[2]-gap),ceil(s[2]-b[0]+gap),floor(s[1]-b[3]-gap),ceil(s[3]-b[1]+gap),ifs,domain)
 def absnum(t):
  z=model.NewIntVar(0,200*acc,'');model.AddAbsEquality(z,t);return z
 def distance(x,y,px,py):
  ax=absnum(x-px);ay=absnum(y-py)
  az=model.NewIntVar(0,200*acc,'');model.AddMaxEquality(az,[ax,ay]);return 2*(ax+ay)+3*az
 locked=[r for r in loc if r not in variables]
 gap=.25-relax
 hgap=.42-relax
 boards=[(h.bounds,.18)for h in holes]+[(fan.bounds,.27),((17.45,43.56,20.50,46.18),.24),((26.1,-.1,36.0,4.65),.28)]
 holesxy=[(h.bounds,.2)for h in holes]
 for r,var in variables.items():
  domain=tuple(q(z) for z in var['zone'])
  lo,hi,bo,to=domain
  x=model.NewIntVar(lo,hi,r+'x');y=model.NewIntVar(bo,to,r+'y')
  variants=[];dx=[];dy=[]
  combos=var.get('combos',[(l,d)for d in var.get('angles',[0,90,180,270])for l in var.get('layers',[1,2])])
  for l,d in combos:
   flag=model.NewBoolVar(r+'-'+str(l)+'-'+str(d))
   b,t,p1=shapeinfo(r,l,d)
   variants.append((flag,l,d,b,t))
   dx.append(q(p1[0])*flag);dy.append(q(p1[1])*flag)
   if l!=var.get('side',orig[r][3]):score.append(q(var.get('flip',1))*5*flag)
   model.Add(x>=ceil(.29-b[0])).OnlyEnforceIf(flag)
   model.Add(y>=ceil(.29-b[1])).OnlyEnforceIf(flag)
   model.Add(x<=floor(62.6245-.29-b[2])).OnlyEnforceIf(flag)
   model.Add(y<=floor(46.097-.29-b[3])).OnlyEnforceIf(flag)
   for shp,ggap in boards:forbid(x,y,b,shp,ggap,[flag],domain)
   for z in locked:
    c,ct=currentbox(z)
    if loc[z][3]==l or fixed_both:forbid(x,y,b,c,gap,[flag],domain)
    else:
     forbid(x,y,b,ct,hgap,[flag],domain)
     forbid(x,y,t,c,hgap,[flag],domain)
   for ly,n,tr in traces:
    if l==ly or t:forbid(x,y,t if t else b,tr.bounds,.22,[flag],domain)
   for via in thru:forbid(x,y,b,P(via['x']*u,via['y']*u).buffer(via['diameter']*u*.5).bounds,.23,[flag],domain)
  model.AddExactlyOne([t[0]for t in variants])
  p1=x+sum(dx);p2=y+sum(dy)
  for typ,targ,w in var.get('aim',[]):
   px,py=(pos(*targ) if isinstance(targ[0],str) else targ)
   score.append(w*distance(p1 if typ==1 else x,p2 if typ==1 else y,q(px),q(py)))
  v[r]=(x,y,domain,variants,p1,p2)
 for j,r in itertools.combinations(v,2):
  x1,y1,d1,c1,px1,py1=v[j];x2,y2,d2,c2,px2,py2=v[r];x=x1-x2;y=y1-y2
  dc=(d1[0]-d2[1],d1[1]-d2[0],d1[2]-d2[3],d1[3]-d2[2])
  for f,l,d,b,t in c1:
   for fk,lk,dk,bk,tk in c2:
    ifs=[f,fk]
    if l==lk:forbid(x,y,b,bk,gap,ifs,dc)
    else:
     forbid(x,y,b,tk,hgap,ifs,dc)
     forbid(x,y,t,bk,hgap,ifs,dc)
 for seq in (('C17','C40','C41'),('C27','C42','C43')):
  available=[r for r in seq if r in v]
  for k,r in enumerate(available):
   if k>0:
    p=available[k-1]
    if variables[p]==variables[r]:model.Add(v[p][0]*2000+v[p][1]<=v[r][0]*2000+v[r][1])
    if variables[r].get('row'):score.append(variables[r]['row']*absnum(v[r][1]-v[p][1]))
 model.Minimize(sum(score))
 solver=cp_model.CpSolver()
 solver.parameters.num_search_workers=6
 solver.parameters.max_time_in_seconds=seconds
 solver.parameters.log_search_progress=False
 res=solver.Solve(model)
 if verbose:print('pack',solver.StatusName(res),round(solver.WallTime(),1),round(solver.ObjectiveValue()/(5*acc),1),round(solver.BestObjectiveBound()/(5*acc),1),flush=True)
 if res not in (cp_model.FEASIBLE,cp_model.OPTIMAL):return
 sol={}
 for k,(x,y,d,options,px,py)in v.items():
  for f,l,deg,b,t in options:
   if solver.BooleanValue(f):
    sol[k]=(solver.Value(x)/acc,solver.Value(y)/acc,deg,l)
    break
 if verbose:print(sol)
 setat(sol)
 if verbose:print(faults())
 if saveas:save(saveas+'.json',where())
 return sol
def wanted():
 return {**{r:dict(zone=(20,55,11,39),aim=[(1,('U4'if n==1 else'U5',7),3),(1,('F'+str(n),2),1)],side=(2 if n==1 else 1),row=2) for n,q in [(1,['C17','C40','C41']),(2,['C27','C42','C43'])]for r in q},
 'RP1':dict(zone=(5,50,3,43),aim=[(1,('R10',2),2)],side=1,flip=3),
 'RP2':dict(zone=(5,50,3,43),aim=[(1,('R13',2),2)],side=1,flip=3)}
def v5():
 v4()
 center('C24',16.35,38.0,0,2)
 center('L1',14.88,21.37,180,2)
 center('R27',13.57,29.92,0,2)
 center('C15',11.75,14.5,0,2)
 center('C2',14.11,10.355,0,2)
 center('C25',19.32,30.18,270,2)
 center('C20',24.39,26.10,90,1)
 center('F4',38.92,39.45,180,1)
if __name__=='__main__':
 startup();v5();z=wanted()
 print(faults(set(a)-set(z)))
 s=packs(z,10,saveas='t5')
 if s:display('t5')

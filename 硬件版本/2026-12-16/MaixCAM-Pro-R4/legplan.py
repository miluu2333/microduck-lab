from silk_setup import *
import layout4 as la
from layout4 import loc,gg,pads,th
sys.path.insert(0,str(r2/'packing/deps'))
from ortools.sat.python import cp_model
from math import hypot
import random
class Mark:
 def __init__(self,v):
  b=v['BBox'];self.id=v['ID'];self.label=v['Text'];self.own=(self.label if v['Kind']=='attribute' else None)
  self.side=v['Layer']-2
  self.box=B(*[b[x]*u for x in ('MinX','MinY','MaxX','MaxY')]);self.width=(b['MaxX']-b['MinX'])*u;self.height=(b['MaxY']-b['MinY'])*u
  self.off=[v['X']*u-self.box.centroid.x,v['Y']*u-self.box.centroid.y]
  self.fs=v['FontSize']; self.num=self.own or self.id
 def sq(self,x,y):
  return B(x-self.width/2,y-self.height/2,x+self.width/2,y+self.height/2)
 def ref(self):
  return tuple(np.round(self.box.centroid.coords[0],4))
 def step(self,x,y):
  return dict(id='silk'+self.num,action='pcb.silk.set',payload=dict(primitiveIds=[self.id],**fmt(x+self.off[0],y+self.off[1])))
def parse(name):
 res={w.num:w for w in map(Mark,texts(name))}
 assert len(res)==102 and set(n76)<set(res)
 return res
def planned(arr):
 spec=read('legends.json');free=spec['free'].copy()
 new=[t for t in arr.values()if not t.own and t.id not in free]
 for side,content,x,y,fs in spec['new']:
  q=min((t for t in new if t.side==side and t.label==content and t.fs==fs),key=lambda t:hypot(t.box.centroid.x-x,t.box.centroid.y-y))
  assert q.box.centroid.distance(P(x,y))<1
  new.remove(q)
  free[q.id]=(side,content,x,y,fs)
 assert not new
 out={}
 for k,(l,s,x,y,f) in free.items():
  assert arr[k].side==l and arr[k].label==s and arr[k].fs==f
  if s in ('DATA','GND','7.4V') and x<6:x=5.965-arr[k].width/2
  if s=='SERVO 7.4V':x=6.57;y=40.05
  if s=='RIGHT' and l==1:x=1.82
  out[k]=(float(x),float(y))
 return out
space=board.buffer(-.203)
def obs(m,allbody=True):
 for r in sorted(gg):
  if m.side==loc[r][3]and r!=m.own and allbody:
   yield r,gg[r],.146
  if m.side==loc[r][3]or th(r):
   for q in pads[r]:yield r+'.pad',q,.214
 for i,h in enumerate(holes):
  yield 'mount'+str(i),h,.19
 yield 'fan',fan,.19
 for t in thru:yield 'via',P(t['x']*u,t['y']*u).buffer(t['diameter']*u/2),.20
def audit(arr,positions=None,allbody=True,verbose=False):
 positions=positions or {k:w.ref() for k,w in arr.items()}
 bad=[]
 squares={k:arr[k].sq(*v)for k,v in positions.items()}
 for k,q in squares.items():
  w=arr[k];n=w.label
  if not space.contains(q):bad.append((n,'outline'))
  for r,z,g in obs(w,allbody):
   if q.distance(z)<g-.002:bad.append((n,r,round(q.distance(z),3)))
  for j,r in squares.items():
   if j>k and w.side==arr[j].side and r.distance(q)<.193:bad.append((n,'text '+arr[j].label,round(r.distance(q),3)))
 if verbose:print('issues',len(bad),bad[:32])
 return bad
def pre():
 a={}
 for n in ('F1','F2','F4','C14','C24','L1','L2','L4','C2'):
  a[n]=gg[n].centroid.coords[0]
 a.update(U9=(7.125,17.78),U2=(7.125,28.185),U3=(7.125,38.44))
 a.update(SW1=(31.39,40.45),U7=(45.18,40.45),J1=(12.26,.737),J2=(47.82,.778))
 for n in ('R3','R18','R4','R1','R2'):a[n]=(gg[n].centroid.x,7.40)
 a.update(CN15=(59,24.0),CN16=(59,6.166),R27=(8.71,28.186),R28=(8.03,28.30),J7=(53.02,24.45))
 return a
def cfg(arr,pos,force=False):
 for k,(x,y) in pre().items():
  p={**pos,k:(x,y)};err=audit(arr,p)
  current=set(audit(arr,pos).__str__().splitlines())
  if not any(b[0]==k or b[1]=='text '+k for b in err):pos[k]=(x,y)
  elif force:print('not used',k,[q for q in err if q[0]==k or q[1]=='text '+k])
 return pos
def candidates(v,arr,held,lim=6.85,debug=False):
 # union of exact stand-off lines round every nearby rectangle and dense local samples
 r=v.own;l=v.side;c=gg[r];x0,y0=c.centroid.coords[0];w,h=v.width/2,v.height/2
 ob=[(z.bounds,g,n)for n,z,g in obs(v) if z.distance(c)<lim+2]
 ob.extend((arr[k].sq(*pt).bounds,.208,'text')for k,pt in held.items()if arr[k].side==l and arr[k].sq(*pt).distance(c)<lim+2)
 x1,y1,x2,y2=c.bounds;X=list(np.arange(x0-lim,x0+lim,.14));Y=list(np.arange(y0-lim,y0+lim,.14))
 X.extend([x0,x1-w-.195,x2+w+.195]);Y.extend([y0,y1-h-.195,y2+h+.195])
 for (b,a,d,e),gap,_ in ob:
  X.extend([b-gap-w-.02,d+gap+w+.02]);Y.extend([a-gap-h-.02,e+gap+h+.02])
 xx,yy=np.meshgrid(np.unique(np.round(X,4)),np.unique(np.round(Y,4)))
 ok=(xx>w+.205)&(xx<62.62-w-.205)&(yy>h+.205)&(yy<46.095-h-.205)
 outer=(xx+w<=x1-.16)|(xx-w>=x2+.16)|(yy+h<=y1-.16)|(yy-h>=y2+.16)
 inside=(xx-w>x1+.34)&(xx+w<x2-.34)&(yy-h>y1+.34)&(yy+h<y2-.34)
 if r in ['C17','C27','C40','C41','C42','C43']:
  # below the center of the 6.3 mm capacitors, avoiding their polarity marks
  inside&=(abs(xx-x0)<.48)&(yy<y0-1.38)&(yy>y0-2.38)
  if r=='C17':inside[:]=False
 elif r in ('RP1','RP2'):
  inside[:]=False
 elif r not in ('C14','C24','C2','L1','L2','L4','J6','U7','SW1','F1','F2','F4'):inside[:]=False
 else: inside&=(np.abs(xx-x0)<.28)&(np.abs(yy-y0)<.28)
 ok&=outer|inside
 # require clean rectangular clearances, even along diagonals
 for (b,a,d,e),gap,n in ob:
  ok&=(xx+w<=b-gap)|(xx-w>=d+gap)|(yy+h<=a-gap)|(yy-h>=e+gap)
 xx=xx[ok];yy=yy[ok];inside=inside[ok]
 if not len(xx):return []
 cost=np.hypot(xx-x0,yy-y0)
 dx=np.maximum(0,np.abs(xx-x0)-(x2-x1)/2-w);dy=np.maximum(0,np.abs(yy-y0)-(y2-y1)/2-h)
 away=np.hypot(dx,dy)
 shift=np.minimum(abs(xx-x0),abs(yy-y0))
 score=(cost*.62+away*.85+.40*shift+.07*cost**2+.8*np.minimum(shift,.20))
 score+=inside*(1.8 if r.startswith('C')else .56)
 score+=np.maximum(0,away-.75)**2*.19
 if r in ('R8','C10','C13'):score+=(yy>y0)*1.6
 if r in ('C20','R11','C23'):score+=(yy<y0)*1.6
 # Diversify choices so labels can leave a tightly packed area in more than one direction.
 out=[];bins={};ranks={}
 for i in np.argsort(score):
  x,y=float(xx[i]),float(yy[i])
  if abs(x-x0)>lim or abs(y-y0)>lim:continue
  k=(round(x/.35),round(y/.35))
  if k in bins:continue
  az=round(math.atan2(y-y0,x-x0)*6/math.pi)%12
  if ranks.get(az,0)>=18:continue
  sq=v.sq(x,y)
  if not space.contains(sq):continue
  bins[k]=1;ranks[az]=ranks.get(az,0)+1
  out.append((x,y,float(score[i]),sq))
  if len(out)>=104:break
 return out
def solve(arr,held,side):
 lst=[k for k,v in arr.items() if v.side==side and k not in held]
 model=cp_model.CpModel();groups={};cv=[];keys=[];allopts=[];cost=[]
 for r in sorted(lst):
  choices=candidates(arr[r],arr,held)
  if not choices:choices=candidates(arr[r],arr,held,11)
  if not choices:raise ValueError(r)
  groups[r]=[]
  for x,y,w,sq in choices:
   flag=model.NewBoolVar('');cv.append(flag);cost.append(round(w*1000)*flag)
   groups[r].append(flag);keys.append(r);allopts.append((sq,x,y))
  model.AddExactlyOne(groups[r])
 print('side',side,'solving',len(groups),len(cv),flush=True)
 form=np.array([e[0]for e in allopts],dtype=object)
 i,j=sh.STRtree(form).query(form,predicate='dwithin',distance=.205)
 for p,q in zip(i[i<j],j[i<j]):
  if keys[p]!=keys[q]:model.AddBoolOr([cv[p].Not(),cv[q].Not()])
 model.Minimize(sum(cost))
 solver=cp_model.CpSolver();solver.parameters.num_search_workers=6;solver.parameters.max_time_in_seconds=18
 state=solver.Solve(model)
 print('fit',solver.StatusName(state),solver.WallTime(),solver.ObjectiveValue(),flush=True)
 assert state in (cp_model.OPTIMAL,cp_model.FEASIBLE)
 return {keys[j]:(x,y) for j,(_,x,y)in enumerate(allopts)if solver.BooleanValue(cv[j])}
def overview(arr,positions):
 print('farthest labels',sorted([(round(P(x,y).distance(gg[k]),2),k)for k,(x,y)in positions.items() if k in gg],reverse=True)[:12])
 print('centers',[(k,round(x,2),round(y,2))for k,(x,y)in positions.items()if k in gg])
def init(name='horizontal'):
 la.startup(name+'-parts.json')
 return parse(name)
def main():
 arr=init()
 pos=planned(arr);audit(arr,pos,verbose=True)
 pos=cfg(arr,pos,True);print('fixed',len(pos))
 assert not audit(arr,pos,verbose=True)
 for l in (1,2):pos.update(solve(arr,pos,l))
 assert set(pos)==set(arr)and not audit(arr,pos,verbose=True)
 save('letter-centers.json',pos)
 overview(arr,pos)
if __name__=='__main__':main()

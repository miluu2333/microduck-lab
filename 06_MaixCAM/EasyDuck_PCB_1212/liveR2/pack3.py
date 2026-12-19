from lay3 import *
init();put('L1',11.40,28.7); put('U4',4.34,28.6);put('C2',4,36.3,90,2);put('U9',1.30,27.45,90,2);put('CN16',12.15,38.15,180,2);put('U3',21.5,39.6,0,2);put('U5',23.45,28.85,0,2);put('U6',45.0,28.68,0,1);put('U10',44,25.9,180,2)
# Place by actual pin offsets, allow both faces where clearance permits
import functools
rect=functools.lru_cache(None)(rect)
def pad(r,num):return next(p for m,p in zip(a[r]['pads'],pads[r]) if m['padNumber']==str(num))
def place(r,x,y,l,angle=0,links=[],both=True,dist=13):
 best=1e6;final=None
 for layer in ([l,3-l] if both else [l]):
  ob=[(o.bounds,gap)for k,o,gap in obs(r,layer)]
  for ang in [angle,(angle+180)%360,(angle+90)%360,(angle+270)%360]:
   g,ps=rect(r,ang,layer);x1,y1,x2,y2=g.bounds
   xx,yy=np.meshgrid(np.arange(max(.4,-x1+.24,x-dist),min(62.37-x2,x+dist),.25),np.arange(max(.4,-y1+.24,y-dist),min(45.85-y2,y+dist),.25));xx=xx.ravel();yy=yy.ravel();ok=np.ones(len(xx),dtype=bool)
   for (ax,ay,bx,by),q in ob:
    if ax>x+dist+x2+q or bx<x-dist+x1-q or ay>y+dist+y2+q or by<y-dist+y1-q:continue
    ok&=(xx+x2<ax-q)|(xx+x1>bx+q)|(yy+y2<ay-q)|(yy+y1>by+q)
   xx=xx[ok];yy=yy[ok]; score=np.hypot(xx-x,yy-y)+float(layer!=l)*4.8+float(ang%180!=angle%180)*.45
   for num,owner,pin,weight in links:
    k=next(i for i,m in enumerate(a[r]['pads']) if m['padNumber']==str(num));p=ps[k].centroid;t=pad(owner,pin).centroid;assert N[r][str(num)]==N[owner][str(pin)],(r,num,owner,pin);score+=weight*np.hypot(xx+p.x-t.x,yy+p.y-t.y)
   for j in np.argsort(score):
    if score[j]>=best:break
    if not board.buffer(-.15).contains(B(xx[j]+x1,yy[j]+y1,xx[j]+x2,yy[j]+y2)):continue
    best=score[j];final=(float(xx[j]),float(yy[j]),ang,layer);break
 if final is None:raise Exception(r)
 put(r,*final)
for i in [1,3,2]:
 ic='U'+str(3+i);x,y,_,l=loc[ic];d=1 if l==1 else -1;il='L'+str(i);lx,ly=loc[il][:2]
 def cap(j,X,Y,ang,targets,both=True):place('C'+str(i*10+j),X,Y,l,ang,targets,both)
 cap(3,x-.25,y+d*2.9,0,[(1,ic,8,2),(2,ic,9,.5)],False)
 cap(0,x+2.7,y+d*1.25,90,[(1,ic,7,2),(2,ic,6,1)],False)
 cap(7,x+2.65,y-d*1.95,90,[(2,ic,5,1.5)])
 cap(1,x-1.6,y+d*6.8,90,[(2 if i==1 else 1,ic,8,1.2)])
 cap(2,x+1.9,y+d*6.8,90,[(1,ic,8,1.2)])
 for j in [4,5]:cap(j,lx+3.1,ly+(7.65 if j==4 else -7.65),0,[(1,il,2,1.2)])
for i in [1,3,2]:
 ic='U'+str(3+i);x,y,_,l=loc[ic];d=1 if l==1 else -1
 for j,dx,dy,pin in [(0,-2.8,-1,10),(1,0,-3.1,2),(2,0,-5,2)]:place('R'+str(5+i*3+j),x+dx,y+dy*d,l,90 if not j else 0,[(1 if not j else 2,ic,pin,1.5)])
 place('C'+str(10*i+6),x,y-d*6.6,l,0,[(2 if N['C'+str(10*i+6)]['2'].startswith('FB') else 1,ic,2,1)])
for r,x,y,ang,tar in [('C4',44,23,0,[(2,'U10',1,2),(1,'U10',6,1)]),('C9',46.8,26,90,[(2,'U10',5,1.5)]),('C7',45,29,0,[(2,'U10',5,1)]),('C8',45,31,0,[(2,'U10',5,1)]),('C19',53,26,90,[(2,'L4',2,1.5)]),('C6',53,23,90,[(2,'L4',2,1)]),('R6',41,27,90,[(1,'U10',3,2)]),('R19',41,28,90,[(2,'U10',3,2)]),('C5',39,28,0,[(1,'U10',3,1)]),('C18',46,28,0,[(2,'U10',4,1)]),('R5',48,29,0,[]),('R20',48,30,0,[]),('D60',43,15,0,[(1,'CN15',1,1)]),('C3',43,17,0,[(2,'CN15',1,1)])]:place(r,x,y,2,ang,tar)
for i,(x,y) in enumerate([(10.8,26),(17,26),(52,31),(14,16)]):place('F'+str(i+1),x,y,2,90 if i==3 else 0,[(1,'J6',2,.35)])
for j,r in enumerate(['C1','R7','R17','R18','R4','R1','R2','R3']):
 target={'C1':(2,8),'R7':(1,3),'R17':(1,2),'R18':(1,6),'R4':(1,5),'R1':(1,1)}.get(r);place(r,14,8+j*1.7,1,0,[(target[0],'U1',target[1],1.2)]if target else [])
for j in range(6):
 ic='U'+str(4+j//2);x,y,ang,l=loc[ic];place('R'+str(21+j),x,y+(j%2)*2,3-l,0,[(1 if j%2 else 2,ic,1,1)])
issues();assert set(loc)==set(props);print('layers',collections.Counter(d[3]for d in loc.values()));print([(k,round(x,1),round(y,1),d,l)for k,(x,y,d,l)in loc.items() if k.startswith(('C','R','F'))]);Path('R3/pos.json').write_text(json.dumps(loc,indent=2))


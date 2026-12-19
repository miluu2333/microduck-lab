from base6 import *
import shapely as sh
from itertools import combinations
data=read('base12.json')
assert not data.get('partial')and data['project']==project
def parts(d):return {v['designator']:v for v in d['components']}
c=data['copper'];old=parts(data);fixed=parts(read('entry-pcb.json'))['J2']
assert all(parts(read(f))['J2']==fixed for f in ['look9b.json','review10.json'])
assert data['semanticSha256']==read('restore12-before.json')['semanticSha256']
X=1882.8332;Y=157.3743;P=2354.8855;Q=494.6841
assert (fixed['x'],fixed['y'],fixed['rotation'])==(X,Y,180)
assert (old['J7']['x']+200,old['J7']['y'],old['J7']['rotation'])==(P,Q,90)
j=copy.deepcopy(old);j['J2']=copy.deepcopy(fixed);j['J7']['x']+=200
for p in j['J7']['pads']:p['x']+=200
for attr in ['minX','maxX']:j['J7']['bbox'][attr]+=200
def pads(a):return {int(v['padNumber']):v for v in a['pads']}
for r in ['J2','J7']:
 assert j[r]['primitiveId']==old[r]['primitiveId'] and old[r]['device']==j[r]['device']
 assert {i:q['net'] for i,q in pads(old[r]).items()}=={i:q['net'] for i,q in pads(j[r]).items()}
assert abs(X-j['J1']['x']-1400)<.05 and Y==j['J1']['y']
def pt(r,i):
 if r=='J2':return round(X+(2.5-(i-1)//2)*100,4),round(Y+(50 if i%2==0 else -50),4)
 return round(P+(-50 if i%2 else 50),4),round(Q-250+(i-1)//2*100,4)
for r in ['J2','J7']:
 for n,p in pads(j[r]).items():assert math.dist(pt(r,n),(p['x'],p['y']))<.07
pairs=[(8,6),(7,5),(6,8),(5,7),(4,10),(3,9),(2,12),(1,11)]
nets=[pads(j['J2'])[a]['net']for a,b in pairs]
assert nets==[pads(j['J7'])[b]['net']for a,b in pairs]
drop={118,119,121,122}|set(range(124,147));ids=[c['lines'][i]['primitiveId']for i in sorted(drop)]
assert all(not c['lines'][i]['locked']and c['lines'][i]['net'] in (nets+['MAIX_3V3']) for i in drop)
assert len([v for v in c['lines']if v['net']in nets])==23
vg=c['vias'][73];assert vg['x']==1598.5317 and vg['net']=='GND' and not vg['locked']
via=dict(x=1579.8855,y=117.6841,net='GND',diameter=24,holeDiameter=12)
routes=[]
def route(n,l,pts,w=12):
 pts=[tuple(round(x,4)for x in pt)for pt in pts]
 for a,b in zip(pts,pts[1:]):
  dx=abs(a[0]-b[0]);dy=abs(a[1]-b[1])
  assert max(dx,dy)>1 and (min(dx,dy)<.0001 or abs(dx-dy)<.0001),(n,a,b)
 for a,b,q in zip(pts,pts[1:],pts[2:]):
  assert (b[0]-a[0])*(q[0]-b[0])+(b[1]-a[1])*(q[1]-b[1])>0,(n,a,b,q)
 routes.append((n,l,w,pts))
def sig(i,l,*corners,w=14):
 a,b=pairs[i];route(nets[i],l,[pt('J2',a),*corners,pt('J7',b)],w)
# per-net fanout, no vias
a=pt('J2',8);t=pt('J7',6)
x=X-0;y=51
sig(0,2,(x,Y),(x,88),(x+88-y,y),(2181,y),(2319,189),(2340,189),(P,189+P-2340),(P,Q-100))
sig(1,1,(X-50+Y-50-59,59),(2053,59),(2082.8332,88.8332),(2082.8332,Q-50-(P-50-2082.8332)))
sig(2,2,(X+100,Y),(2050,Y),(2082.8332,Y+32.8332),(2082.8332,Q-(2290-2082.8332)),(2290,Q),(P,Q))
sig(3,1,(X+100,Y),(X+100,Q+50-((P-50)-(X+100))))
sig(4,2,(X+150,Q+100-(2290-X-150)),(2290,Q+100),(P,Q+100))
sig(5,2,(1998,Y-50),(1948,Y),(1915,Y),(X,Y+1915-X),(X,Q+150-(P-50-X)))
sig(6,1,(X+250,Q-100-(2290-X-250)),(2290,Q-100),(2320,Q-100),(P,Q-100+P-2320),(P,Q+200))
sig(7,1,(X+250-(Y-50-32),32),(1840,32),(1782.8332,32+1840-1782.8332),(1782.8332,Q+250-(P-50-1782.8332)))
route('MAIX_3V3',16,[(859.8855,219.6841),(X-250-(219.6841-(Y+50)),219.6841),pt('J2',12)],30)
route('MAIX_3V3',16,[pt('J2',11),pt('J2',12),(X-250,249),(X-221,278),(P-50-(278-Q+250),278),pt('J7',1)],30)
def padgeo(p):
 if 'width'not in p:
  ar=[m for m in p['shape'][1]if type(m)!=str];return sh.Polygon(list(zip(ar[::2],ar[1::2]))).buffer(0)
 x,y,w,h=(p[t]for t in ['x','y','width','height'])
 if p['shape'][0]=='ELLIPSE'and w==h:return sh.Point(x,y).buffer(w/2,quad_segs=48)
 return sh.box(x-w/2,y-h/2,x+w/2,y+h/2)
def seg(v):return sh.LineString([(v['startX'],v['startY']),(v['endX'],v['endY'])]).buffer(v['lineWidth']/2)
def check():
 obs=[];ch=[]
 for r,a in j.items():
  for p in a['pads']:
   if p['x']<1400 or p['y']>1000:continue
   obs.append((r+'.'+p['padNumber'],p['net'],p['layer'],padgeo(p)))
   if r in ['J2','J7']:ch.append(obs[-1])
 for i,v in enumerate(c['lines']):
  if i not in drop:obs.append(('old'+str(i),v['net'],v['layer'],seg(v)))
 for i,v in enumerate(c['vias']+[via]):
  if i!=73:obs.append(('via'+str(i),v['net'],12,sh.Point(v['x'],v['y']).buffer(v['diameter']/2)))
 ch.append(obs[-1])
 for i,v in enumerate(c['fills']):
  b=v['bbox'];obs.append(('hole'+str(i),None,12,sh.Point((b['minX']+b['maxX'])/2,(b['minY']+b['maxY'])/2).buffer((b['maxX']-b['minX'])/2)))
 for i,(n,l,w,pts)in enumerate(routes):
  obs.append(('new'+str(i),n,l,sh.LineString(pts).buffer(w/2,quad_segs=48)));ch.append(obs[-1])
 board=sh.Polygon(data['outline']['points']).buffer(0)
 issues=[];gaps=[]
 for r,n,l,g in ch:
  if not board.buffer(-10).contains(g):issues.append((r,'edge',g.distance(board.boundary)))
  for t,m,k,h in obs:
   if t==r or n==m or (l!=12 and k!=12 and l!=k):continue
   dist=g.distance(h);gaps.append((round(dist,3),r,t))
   if dist<6.05:issues.append((r,t,round(dist,3)))
 print('issues',issues[:25], 'gaps',sorted(gaps)[:12])
 return issues
if __name__=='__main__':check()

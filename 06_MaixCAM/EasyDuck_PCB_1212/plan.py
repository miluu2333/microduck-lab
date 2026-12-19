from parts import *
import shapely as sh,math,csv,itertools
from shapely import affinity as af
def line(p):
 xy=[x*.0254 for x in p if type(x)!=str];return list(zip(xy[::2],xy[1::2]))
board=sh.Polygon(line(next(v for v in a['POLY'].values() if v['layerId']==11)['path']));holes=[sh.Polygon(line(v['path'][0])) for v in a['FILL'].values()];P=sh.Point;B=sh.box
cx,cy=31.4469,13.4715
mount=[P(cx+dx,cy+dy).buffer(.85) for dx in [-6,6] for dy in [-6,6]];vent=P(cx,cy).buffer(6.75,quad_segs=64);fan=B(cx-7.5,cy-7.5,cx+7.5,cy+7.5);cpu=B(cx-4.5,cy-4.5,cx+4.5,cy+4.5)
pos={};geom={};pads={};through={}
def put(r,x,y,ang=0,l='T'):
 pos[r]=(x,y,ang,l);f=docs[fp[r]];a=[];pts=[];pth=[]
 def tr(q):return af.translate(af.rotate(q,ang,(0,0)),x,y)
 for p in f['PAD'].values():
  dp=p['defaultPad'];u,v=p['centerX']*.0254,p['centerY']*.0254
  if dp['padType']=='POLYGON':q=sh.Polygon(line(dp['path'])).buffer(0)
  else:
   w,h=dp['width']*.0127,dp['height']*.0127;q=P(u,v).buffer(w) if dp['padType']=='ROUND' and w==h else af.rotate(B(u-w,v-h,u+w,v+h),p['padAngle'],(u,v))
  a.append(tr(q));pts.append(q)
  if p['layerId']==12:pth.append(tr(q))
 for q in f['POLY'].values():
  if q['layerId']==3 and 'L' in q['path'] and 'ARC' not in q['path']:pts.extend(P(z) for z in line(q['path']))
 g=sh.union_all(pts).envelope
 if r=='U10':g=g.union(B(-1.6,-1.5,1.6,1.5)).envelope
 if r in ['Q9','Q10']:g=g.union(B(-1.5,-1.55,1.5,1.55)).envelope
 geom[r]=tr(g);pads[r]=a;through[r]=sh.union_all(pth)
put('J1',12.2631,3.9973,0,'B');put('J2',47.824,3.9973,180,'B');put('J6',5.65,14.75,0,'B');put('U7',52.4,14.2,270,'B')
for j,x in enumerate([1.45,21.5,41.55]):
 def cell(r,dx,dy,angle=0):put(r,x+dx,dy-1.82,angle)
 cell('U'+str(4+j),3.52,30.5);cell('L'+str(j+1),12.25,31.72)
 for i,(dx,dy,ang) in enumerate([(6.21,31.6,90),(1.75,36.73,90),(5.24,36.73,90),(3.5,33.23,0),(10.1,24.85,0),(15.8,24.85,0),(4.08,24.2,0),(6.21,28.5,90)]):cell('C'+str((j+1)*10+i),dx,dy,ang)
 for i,(dx,dy,ang) in enumerate([(.88,29.7,90),(3.35,27.6,0),(3.35,25.9,0)]):cell('R'+str(8+j*3+i),dx,dy,ang)
 xx=[12.25,32.35,52.4][j];put('J'+str(15+j),xx,36.99,0,'B');put('RP'+str(1+j),xx,43.21,90);put('F'+str(1+j),[13.8,25.9,48.9][j],29.5,0,'B')
put('CN15',44.6,11.5,0,'B')
put('U8',42.05,38.7,180,'B')
put('U3',21.48,38.8,180,'B')
put('U2',60.95,28.0,90,'B')
put('U9',1.55,27.4,270,'B')
put('J7',20.8,12.4,90,'B')
put('C2',44.65,16.9)
put('U1',14.7,10.25)
for i,r in enumerate(['C1','R1','R2','R3','R4','R7','R17','R18']):put(r,13.2+3.3*(i%2),[7.7,12.95,14.75,16.55][i//2])
for r,x,y,ang in [('Q9',43.2,16.1,0),('Q10',47.2,16.1,0),('D60',45.3,18.9,0),('R299',49.1,19.1,0),('R298',41,19.1,0),('R300',44.2,20.45,0),('C3',40.3,16,90)]:put(r,x,y,ang,'B')
for r,x,y,ang in [('U10',34,26,0),('L4',39.2,26,180),('C8',30.5,26,90),('C7',28.7,26,90),('C9',32.75,23.5,0),('C19',42.9,26.5,90),('C6',42.9,23.5,90),('C4',36,29,0),('C5',36.2,22.2,0),('C18',29.5,23.65,0),('R5',31,22.03,0),('R6',39.2,22.2,0),('R19',33.5,22.03,0)]:put(r,x,y,ang,'B')
put('R8',1.5,23.55,0)
for j,x in enumerate([1.45,21.5,41.55]):
 put(f'L{j+1}',x+12.25,29.85)
 put(f'C{10*j+11}',x+1.75,34.9,90)
 put(f'C{10*j+12}',x+5.24,34.9,90)
 put(f'C{10*j+14}',x+10.1,22.25)
 put(f'C{10*j+15}',x+15.8,22.25)
 put(f'C{10*j+16}',x+4.08,22.38)
put('L2',34.45,30.51,90);put('C24',31.6,23.28);put('C25',37.2,23.28)
put('R8',1.65,23.52,0)
def check():
 print(len(pos),'missing',set(parts)-set(pos));
 for r,g in geom.items():
  if r not in ['U7','J6','U8','U9','U2','U3'] and not board.buffer(-.15).contains(g):print('outside',r,g.bounds)
  if any(not board.buffer(-.3).contains(p) for p in pads[r]):print('pad edge',r)
  if g.distance(fan)<.25:print('fan',r,g.bounds)
  if any(g.distance(h)<.65 for h in holes):print('hole',r)
 for r,s in itertools.combinations(pos,2):
  if pos[r][3]==pos[s][3]:dist=geom[r].distance(geom[s])
  else:dist=min([geom[k].distance(through[m]) for k,m in [(r,s),(s,r)] if not through[m].is_empty] or [99])
  if dist<.21:print('near',r,s,round(dist,3),*[tuple(round(v,2) for v in geom[k].bounds) for k in (r,s)])
if __name__=='__main__':check()


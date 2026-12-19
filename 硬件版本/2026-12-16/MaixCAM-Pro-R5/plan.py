from base5 import *
sys.path.insert(0,str(R4.parent/'MaixCAM-Pro-R2/交付/核对数据'))
from scope_compare import read_export
u=.0254
TOP=1;BOT=2;I=16;G=15
R='+7V4_SERVO'; l='VIN_LEFT';r='VIN_RIGHT';v='VBAT_3S';aux='VIN_AUX';fan='FAN_5V';g='GND';pa='CSP_LEFT';pb='CSP_RIGHT';ma='MAIX_3V3';s5='VCC5V0_SYS'
def point(x):return tuple(float(q)for q in mm(x))
def bb2(m):
 x,y=pos[m]
 return geo[m].bounds
def roundq(p):return tuple(round(float(q),6) for q in p)
def arcpts(x,y,X,Y,s,deg=3):
 if abs(s)<.0001:return [(X,Y)]
 a=math.radians(s);t=math.tan(a/2);cx=(x+X)/2-(Y-y)*.5/t;cy=(y+Y)/2+(X-x)*.5/t
 n=max(3,math.ceil(abs(s)/deg))
 v=complex(x-cx,y-cy)
 return [(cx+q.real,cy+q.imag) for q in [v*complex(math.cos(a*t/n),math.sin(a*t/n))for t in range(1,n)]]+[(X,Y)]
def polypts(src,sign=1):
 out=[src[:2]];i=2
 while i<len(src):
  dam=src[i]
  if dam=='L':i+=1
  if dam=='ARC':
   out+=arcpts(*out[-1],*src[i+2:i+4],sign*src[i+1]);i+=4
  else:
   assert type(src[i])!=str,src[i];out.append(src[i:i+2]);i+=2
 return [(round(x*u,6),round(y*u,6)) for x,y in out]
def cached():
 if not Path('original5.json').exists():
  a1=read_export('before.epro2')['docs']; data=a1[pcb]['rows']
  save('original5.json',dict(docs={k:v['sha256']for k,v in a1.items()},rows=data))
 return read('original5.json')
source=cached()
def kind(typ,src=source['rows']):return {json.loads(k)[1]:v for k,v in src.items()if json.loads(k)[0]==typ}
tdrop=kind('TEARDROP')
def tear(t):return Poly(polypts(t['path'])).buffer(0).union(Poly(polypts(t['path'],-1)).buffer(0))
def stdpoly(m):
 if pads[m]['shape'][0]!='OVAL':return geo[m]
 x,y=pos[m];w,h=pads[m]['width']*u,pads[m]['height']*u
 if w>h:seg=LS([(x-(w-h)/2,y),(x+(w-h)/2,y)])
 else:seg=LS([(x,y-(h-w)/2),(x,y+(h-w)/2)])
 return seg.buffer(min(w,h)/2,quad_segs=32)
def txy(t):return [tuple(t[side+p]*u for p in ('X','Y'))for side in ('start','end')]
def linegeo(p,q,w):return LS([p,q]).buffer(w/2,quad_segs=24)
def same(a,b):return math.dist(a,b)<.00005
def geomobj(ty,n,l,data,gg,key,group,old=False):return dict(ty=ty,n=n,l=l,d=data,geom=gg,key=key,group=group,old=old)
def wo(o):return {k:v for k,v in o.items()if k!='geom'}
def objname(m):return f"{m['key']}/{m['n'] or 'NC'} L{m['l']}"
def nm(p):return names[p] if p in names else p
def automatic(p,q,style):
 x,y=p;xx,yy=q;dx=xx-x;dy=yy-y;m=min(abs(dx),abs(dy))
 if m<.00005 or abs(abs(dx)-abs(dy))<.00005:return []
 a=math.copysign(m,dx);b=math.copysign(m,dy)
 if style in ('d','D'):return [(x+a,y+b)]
 if style in ('f','F'):return [(xx-a,yy-b)]
 if style=='X':return [(xx,y)]
 if style=='Y':return [(x,yy)]
 if style=='s':
  return [(x+(dx-a)/2,y+(dy-b)/2),(xx-(dx-a)/2,yy-(dy-b)/2)]
 if style=='c':
  return [(x+a/2,y+b/2),(xx-a/2,yy-b/2)]
 raise ValueError(style)
def flatten(p):
 q=[]
 for a in p:
  if not q or not same(q[-1],a):q.append(a)
  while len(q)>2:
   x,y=q[-3];xx,yy=q[-2];xxx,yyy=q[-1]
   if abs((xxx-xx)*(yy-y)-(yyy-yy)*(xx-x))>1e-5 or (xxx-xx)*(xx-x)+(yyy-yy)*(yy-y)<0:break
   q.pop(-2)
 return q
class Board:
 def __init__(self,rm=(),revia=()):
  self.obs=[];self.add=[];self.pours=[];self.removed=[];self.group='start';self.discrete=[]
  for k,t in pads.items():self.obs.append(geomobj('pad',names[k],ly[k],pos[k],stdpoly(k),k,'pad',True))
  for i,t in enumerate(c['lines']):
   if i in rm:self.removed.append(t['primitiveId']);continue
   p,q=txy(t);w=t['lineWidth']*u
   self.obs.append(geomobj('line',t['net'],t['layer'],[p,q,w],linegeo(p,q,w),f'oL{i}','old',True))
  for i,t in enumerate(c['vias']):
   if i in revia:self.removed.append(t['primitiveId']);continue
   p=(t['x']*u,t['y']*u)
   self.obs.append(geomobj('via',t['net'],12,[p,t['diameter']*u,t['holeDiameter']*u],P(p).buffer(t['diameter']*u/2),f'oV{i}','old',True))
  for i,(key,t)in enumerate(tdrop.items()):
   if any(v in self.removed for v in t['refs']):continue
   self.obs.append(geomobj('td',t['netName'],t['layerId'],key,tear(t),f'oT{i}','old',True))
 def set(self,s):self.group=s
 def addo(self,ty,n,l,data,z):
  n=nm(n);assert n and n in nets and l in [1,15,16,2,12],(n,l)
  id=len(self.add);o=geomobj(ty,n,l,data,z,str(id)+ty[0].upper(),self.group)
  self.obs.append(o);self.add.append(o)
  return o
 def line(self,n,l,w,*points,mode='d'):
  pts=[];sty=mode;n=nm(n)
  for pp in points:
   if type(pp)==str and '.'not in pp:sty=pp;continue
   if type(pp)==str:assert names[pp]==n and l in layer(ly[pp]),(pp,l,n)
   p=point(pp)
   if pts:pts.extend(automatic(pts[-1],p,sty))
   pts.append(p);sty=mode
  pts=flatten(list(map(roundq,pts)))
  if len(pts)>2 and math.dist(*pts[:2])<.025:pts=pts[1:]
  if len(pts)>2 and math.dist(*pts[-2:])<.025:pts=pts[:-1]
  for p,q in zip(pts,pts[1:]):
   assert math.dist(p,q)>.00001
   self.addo('line',n,l,[p,q,w],linegeo(p,q,w))
  return pts[-1]
 def via(self,n,x,y=None,dia=.61,h=.305):
  p=roundq(x if y is None else (x,y));self.addo('via',n,12,[p,dia,h],P(p).buffer(dia/2,quad_segs=32));return p
 def vv(self,n,xs,ys,dia=.635,h=.305):
  return [self.via(n,x,y,dia,h)for y in ys for x in xs]
 def stub(self,p,x,y,w=.32,mode='d',dia=.61):
  pt=self.via(p,x,y,dia)
  self.line(p,ly[p],w,p,pt,mode=mode)
  return pt
 def fill(self,n,l,*pts):
  p=flatten([roundq(a)for a in pts]);z=Poly(p);assert z.is_valid and z.area>.001,(n,p)
  self.addo('fill',n,l,p,z.buffer(.00255),)
 def rect(self,n,l,x,y,X,Y,s=0):
  assert X>x and Y>y and (s*2<=min(X-x,Y-y)+.0001)
  if s==0:self.fill(n,l,(x,y),(X,y),(X,Y),(x,Y))
  else:self.fill(n,l,(x+s,y),(X-s,y),(X,y+s),(X,Y-s),(X-s,Y),(x+s,Y),(x,Y-s),(x,y+s))
 def pour(self,n,l,xy,title=''):
  if hasattr(xy,'exterior'):xy=list(xy.exterior.coords)[:-1]
  xy=[roundq(p)for p in xy]
  assert len(xy)>=3 and Poly(xy).is_valid and n in nets
  self.pours.append(dict(n=n,l=l,xy=xy,title=title,group=self.group))
 def check(self,verbose=1,warn=False,strict=.157,only=None):
  probs=[];notes=[]
  lst=self.obs;tree=sh.STRtree([o['geom']for o in lst])
  for i,o in enumerate(lst):
   if o['old']:continue
   if only and o['group']not in only:continue
   f=o['geom'];t=o['ty'];key=objname(o)
   if not board.contains(f) or f.distance(board.boundary)<.297:probs.append(('edge',key,round(f.distance(board.boundary),3)))
   for j,h in enumerate(holes):
    if f.distance(h)<.32:probs.append(('hole',key,j,round(f.distance(h),3)))
   for j in tree.query(f,predicate='dwithin',distance=.35):
    if j>=i:continue
    m=lst[j];s=m['ty']
    if m['l']!=o['l'] and m['l']!=12 and o['l']!=12:continue
    e=m['geom'];b=objname(m);dist=round(f.distance(e),5)
    if m['n']==o['n']:
     if t=='via'and s=='pad' and dist<.085:probs.append(('via to own pad',key,b,dist))
     if t=='via'and s=='via' and dist<.058:probs.append(('nearby vias',key,b,dist))
     if t=='line'and s=='line' and dist<.00001:
      seg1=LS(o['d'][:2]);seg2=LS(m['d'][:2])
      if seg1.intersection(seg2).length>.005:probs.append(('duplicate',key,b,round(seg1.intersection(seg2).length,3)))
     continue
    if dist<strict:probs.append(('spacing',key,b,dist))
    elif warn and dist<.192:notes.append((key,b,round(dist,4)))
  if verbose:
   print('new',Counter(q['ty']for q in self.add),'removed',len(self.removed),'pours',len(self.pours),'issues',len(probs))
   for q in probs[:50]:print(*q)
   if warn:print('below .192mm',len(notes),notes[:20])
  return probs
 def dump(self,f):save(f,dict(before=d['semanticSha256'],removed=self.removed,objects=list(map(wo,self.add)),pours=self.pours))
 def touch(self,targets=None,verbose=1):
  par=list(range(len(self.obs)))
  def rootof(x):
   while par[x]!=x:par[x]=par[par[x]];x=par[x]
   return x
  bynet=defaultdict(lambda:defaultdict(list))
  tree=sh.STRtree([o['geom']for o in self.obs])
  for i,o in enumerate(self.obs):
   if not o['n']or targets and o['n'] not in targets:continue
   for j in tree.query(o['geom'],predicate='intersects'):
    if j>=i:continue
    b=self.obs[j]
    if o['n']==b['n'] and (o['l']==12 or b['l']==12 or o['l']==b['l']):par[rootof(j)]=rootof(i)
  for i,o in enumerate(self.obs):
   if not o['n']or targets and o['n']not in targets:continue
   bynet[o['n']][rootof(i)].append(o)
  fail=[]
  for k,objs in sorted(bynet.items()):
   if len(objs)>1:
    msg=[' '.join([o['key']for o in v if o['ty']=='pad']or [o['key'] for o in v][:3])for v in objs.values()]
    fail.append((k,msg))
    if verbose: print(k,' | '.join(msg))
  return fail
if __name__=='__main__':
 print('td',len(tdrop),len(source['docs']),[(k,x.get('layerId'),x.get('thickness'),x.get('name')) for k,x in kind('LAYER_PHYS').items()])
 Board().touch(['MAIX_3V3','TX_EN_N','DATA','SERVO_TX'])


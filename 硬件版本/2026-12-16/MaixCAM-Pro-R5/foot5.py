from plan import *
def gather():
 if not Path('foot-origin.json').exists():
  docs=read_export('before.epro2')['docs'];ks={m['parentId']:m['value']for m in kind('ATTR').values()if m['key']=='Footprint'}
  data={}
  for r0,body in A.items():
   pid=body['primitiveId']; ps=kind('PAD',docs[ks[pid]]['rows'])
   canvas=kind('CANVAS',docs[ks[pid]]['rows'])['CANVAS']
   for a,p in ps.items(): data[pid+a]=dict(p,org=(canvas['originX'],canvas['originY']))
  save('foot-origin.json',data)
 return read('foot-origin.json')
fd=gather();cs=kind('COMPONENT')
def oval(x,y,w,h):
 if abs(w-h)<.000001:return P(x,y).buffer(w/2,quad_segs=64)
 a=max(0,(w-h)*.5);b=max(0,(h-w)*.5)
 return LS([(x-a,y-b),(x+a,y+b)]).buffer(min(w,h)*.5,quad_segs=64)
def exact(k):
 v=pads[k];pp=fd[v['primitiveId']];com=cs[A[own[k]]['primitiveId']]
 x,y=pp['centerX']-pp['org'][0],pp['centerY']-pp['org'][1]
 if com['layerId']==2:y=-y
 a=math.radians(com['angle']);xx=u*(com['x']+math.cos(a)*x-math.sin(a)*y);yy=u*(com['y']+math.sin(a)*x+math.cos(a)*y)
 assert math.dist(pos[k],(xx,yy))<.0023,(k,pos[k],xx,yy)
 t=pp['defaultPad'];typ=t['padType']
 if typ=='POLYGON':z=stdpoly(k)
 else:
  w,h=t['width']*u,t['height']*u
  if round(v['rotation']/90)%2:w,h=h,w
  assert abs(w-v['width']*u)<.002 and abs(h-v['height']*u)<.002,(k,w,h,v)
  if typ in ('OVAL','ELLIPSE'):z=oval(xx,yy,w,h)
  elif typ=='RECT':
   assert not t.get('radius')
   z=B(xx-w*.5,yy-h*.5,xx+w*.5,yy+h*.5)
  else:raise ValueError(typ)
 hole=pp['hole'];hz=None
 if hole and v['layer']==12:
  assert pp['plated']
  w,h=hole['width']*u,hole['height']*u
  if w!=h and v['width']<v['height']:w,h=h,w
  hz=oval(xx,yy,w,h);assert z.contains(hz)
 return z,hz,(xx,yy)
details={k:exact(k)for k in pads}
def precise(k):return details[k][0]
drills={k:details[k][1]for k in details if details[k][1]!=None}
centers={k:details[k][2]for k in pads}
if __name__=='__main__':
 print(len(fd),len(pads),len(drills),max((stdpoly(k).hausdorff_distance(precise(k)),k) for k in pads))


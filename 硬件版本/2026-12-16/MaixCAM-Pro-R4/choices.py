from pack5 import *
def candidate_grid(r,unfixed,dx=.2,angles=(0,90),layers=(1,2),win=(3.3,59.5,3.3,43.0),gap=.25,hgap=.41):
 x0,x1,y0,y1=win
 X,Y=np.meshgrid(np.arange(x0,x1,dx),np.arange(y0,y1,dx))
 ret=[]
 for l in layers:
  for d in angles:
   g,t,p1=shapeinfo(r,l,d)
   valid=np.ones_like(X,dtype=bool)
   def test(b,bb,w):
    if b==None or bb==None:return
    x,y,u,v=bb
    valid[:]&=(X+b[2]<=x-w)|(X+b[0]>=u+w)|(Y+b[3]<=y-w)|(Y+b[1]>=v+w)
   valid[:]&=(X+g[0]>=.29)&(X+g[2]<=62.33)&(Y+g[1]>=.29)&(Y+g[3]<=45.80)
   for h in holes+[fan]:test(g,h.bounds,.26)
   for b in [(17.45,43.56,20.5,46.18),(26.1,-.1,36.0,4.65)]:test(g,b,.24)
   for z in set(loc)-set(unfixed):
    c,ct=currentbox(z)
    if loc[z][3]==l:test(g,c,gap)
    else:
     test(t,c,hgap)
     if th(z):
      for v in pads[z]:test(g,v.bounds,hgap)
   for ly,n,tr in traces:
    if ly==l or t:test(t or g,tr.bounds,.21)
   for via in thru:test(g,P(via['x']*u,via['y']*u).buffer(via['diameter']*u*.5).bounds,.21)
   rows=np.stack((X[valid],Y[valid]),axis=-1)
   for x,y in rows:ret.append((round(float(x),4),round(float(y),4),d,l))
 return np.array(ret).reshape((-1,4))
def spans(r,z):
 c=candidate_grid(r,z,.15)
 for l in [1,2]:
  for d in [0,90]:
   pts=c[(c[:,3]==l)&(c[:,2]==d)]
   bands=[]
   while len(pts)>0:
    x,y=pts[0][:2];near=pts[(abs(pts[:,0]-x)<4.0)&(abs(pts[:,1]-y)<3.4)]
    bands.append('%.1f-%.1f/%.1f-%.1f'%(near[:,0].min(),near[:,0].max(),near[:,1].min(),near[:,1].max()))
    pts=pts[~((abs(pts[:,0]-x)<4.0)&(abs(pts[:,1]-y)<3.4))]
   print(r,l,d,' '.join(bands))
def v7():
 v6()
 center('C15',10.15,13.51,270,1);center('C2',14.56,10.37,0,2)
if __name__=='__main__':
 startup();v7();z=wanted()
 for r in ['C17','RP1']:spans(r,z)
 print(faults(set(loc)-set(z)))

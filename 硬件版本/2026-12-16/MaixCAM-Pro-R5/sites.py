from routing import *
def sites(b,n,x,y,X,Y,step=.12,ignore=(),sep=.21,ownsep=.108,rad=.305):
 xy=np.stack(np.meshgrid(np.arange(x,X,step),np.arange(y,Y,step)),axis=2).reshape(-1,2)
 pp=sh.points(xy);box=B(x,y,X,Y)
 for o in b.obs:
  if o['key'] in ignore:continue
  if o['n']==n and o['ty']not in ('pad','via'):continue
  sep1=rad+(ownsep if o['n']==n else sep)
  obj=o['geom']
  if sh.dwithin(obj,box,sep1):
   ok=~sh.dwithin(pp,obj,sep1)
   pp=pp[ok];xy=xy[ok]
 for geo1 in [*holes,board.boundary]:
  if sh.dwithin(geo1,box,.9):
   ok=~sh.dwithin(pp,geo1,.46+rad)
   pp=pp[ok];xy=xy[ok]
 return np.round(xy,4)
def find(b,points,to=.1):
 for key in points.split():
  x,y=pos[key];pts=sites(b,names[key],x-6,y-6,x+6,y+6,to)
  if not len(pts):print('none',key);continue
  shown=[]
  for j in np.argsort(np.linalg.norm(pts-np.array([x,y]),axis=1)):
   if len(shown)==5:break
   if all(math.dist(pts[j],q)>.96 for q in shown):shown.append(pts[j])
  print(key,nums(pos[key]),' '.join(nums(q)for q in shown))
if __name__=='__main__':find(make(),'U4.21 C12.2 U5.21 C13.2 C22.2 C11.2 C23.2 C21.2 C22.1 C12.1')


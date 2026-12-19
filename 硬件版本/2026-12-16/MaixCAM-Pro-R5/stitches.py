from cu5 import *
# Coordinates at existing copper contacts. Prefer at least two ground sheets, wherever practical both surfaces also.
targets=[
 (2.2,6.6),(6.3,7.4),(7.6,1.39),(18.5,1.39),(24.6,1.39),
 (6.78,16.3),(6.78,19.3),(6.78,26.9),(6.78,29.7),(6.78,37.55),(6.7,42.4),
 (11,16.6),(14.55,19.0),(14.55,27.4),
 (14.75,42.5),(19.9,44.2),(25.3,44.2),(30.7,44.2),(36.1,44.2),
 (20.0,17.8),(21.95,14.0),(23.05,10.5),(24,6.9),(31.42,5.52),(38.94,6.86),
 (39.2,16.23),(38.35,11.13),(35.45,34.4),(41.03,40.1),(46.96,35.2),(50.28,33.7),
 (36.7,1.39),(41.93,1.39),(48.93,1.39),(55.24,1.39),
 (57.1,6.20),(61.2,6.24),(61.2,12.34),(61.2,21.8),(61.2,28.56),(61.2,34.0),(57.6,38.4),(55.4,43.3),
 (52.78,27.02),(52.78,29.97),(56.42,27.02),(56.42,29.97),
 (50.7,15.00),(46.46,15.4),(45.81,19.0),(48.6,19.67),(49.4,9.6),(55.86,22.17),
 (24.47,37.2),(21.5,34.9),(29.6,41.4),(37.54,24.34)]
def choose(b):
 hard=[];same=[];planes=defaultdict(list)
 for o in b.obs:
  if o['n']==g and o['ty']in ('poured','fill'):planes[o['l']].append(o['geom'])
  if o['ty']in ('poured','spoke'):continue
  if o['n']!=g:hard.append(o['geom'])
  elif o['ty']in ('via','pad'):same.append(o['geom'])
 indices=[sh.STRtree(x) for x in [hard,same,holes+[board.boundary]]]
 planes={k:sh.union_all(v)for k,v in planes.items()}
 safe={k:pv.buffer(-.308)for k,pv in planes.items()}
 for pv in safe.values():sh.prepare(pv)
 for pv in planes.values():sh.prepare(pv)
 result=[]
 for x,y in targets:
  xy=np.stack(np.meshgrid(np.arange(-1.8,1.9,.1)+x,np.arange(-1.8,1.9,.1)+y),axis=2).reshape(-1,2)
  xy=np.round(xy[np.linalg.norm(xy-(x,y),axis=1)<1.88],3)
  for ix,lim in zip(indices,[.565,.58,.907]):
   bad=ix.query(sh.points(xy),predicate='dwithin',distance=lim)[0]
   xy=np.delete(xy,bad,axis=0)
  for p,layers0 in result:xy=xy[np.linalg.norm(xy-p,axis=1)>1.85]
  if not len(xy):continue
  pp=sh.points(xy)
  n1=sh.contains(planes[1],pp);n2=sh.contains(planes[2],pp)
  strong1=sh.contains(safe[1],pp);strong2=sh.contains(safe[2],pp)
  ok=sh.contains(safe[15],pp) & (strong1|strong2)
  if not ok.any(): continue
  pscore=np.linalg.norm(xy-(x,y),axis=1)+.44*(~strong1)+.44*(~strong2)+.33*(~n1)+.33*(~n2)
  where=np.argmin(np.where(ok,pscore,1e6))
  result.append((xy[where].tolist(),[j for u0,j in [(n1,1),(n2,2)]if u0[where]]))
 return result
if __name__=='__main__':
 b=normalize('strength11',include_detached=True)
 picks=choose(b);save('stitch.json',[a for a,u0 in picks])
 print(len(picks),[nums(k)+'/'+str(h[0])for k,h in picks if len(h)<2])
 print(' '.join(nums(k)for k,h in picks))
 from maps5 import plot
 plot(b,1,'proposed',[k for k,h in picks])


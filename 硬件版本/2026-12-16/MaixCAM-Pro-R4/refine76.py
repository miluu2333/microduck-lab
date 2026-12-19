from legplan import *
def refine(src='horizontal'):
 arr=init(src)
 for r,x,y,d in (
  ('C25',19.24,30.443,270), ('R9',21.985,31.72,180), ('R10',25.185,31.72,0),
  ('R21',24.47,33.280,0),('R22',26.79,33.280,0),
  ('C22',29.92,31.35,270),
  ('C4',48.735,16.59,90),('C9',49.05,19.28,270),('C18',48.75,22.07,270)):
  la.center(r,x,y,d,2)
 return arr
def presets(t):
 pos=planned(t)
 pos=cfg(t,pos)
 for r in ('C11','C12','C21','C22','R28'):
  pos[r]=gg[r].centroid.coords[0]
 pos.update(R21=(24.47,34.375),R22=(26.79,34.375),C25=(19.24,27.886),C4=(49.92,16.18),R10=(27.46,32.145),R9=(27.46,31.185))
 return pos
def longshow(arr,pos):
 for r,(x,y)in sorted(pos.items(),key=lambda it:-P(*it[1]).distance(gg[it[0]])if it[0]in gg else 0)[:22]:
  q=arr[r].sq(x,y)
  print(r,round(x,2),round(y,2),round(q.distance(gg[r]),2))
def trylay():
 arr=refine()
 print(la.faults());la.display('m1')
 pos=presets(arr);errors=audit(arr,pos,verbose=True)
 if errors:return
 for l in (1,2):pos.update(solve(arr,pos,l))
 assert set(pos)==set(arr)and not audit(arr,pos,verbose=True)
 save('leg1.json',pos);longshow(arr,pos)
if __name__=='__main__':trylay()


from p11 import *
def p12():
 p10()
 for r in ['J3','J4','J5']:
  for z in [gg,loc,pads,a]:z.pop(r)
 center('C11',29.43,25.80,90,2)
 center('C14',15.16,22.48,0,1)
 for r in ['U5','C20','R11','C23','L2']:
  x,y,d,l=loc[r];put(r,x+.41,y,d,l)
 center('C12',23.89,23.935,270,1)
 center('R12',27.38,23.96,180,1)
 center('R13',27.38,22.12,0,1)
 center('R23',30.12,24.10,0,1)
 center('R24',30.12,22.63,0,1)
 center('C21',34.41,26.36,270,1)
 center('C8',43.91,22.875,0,2)
 center('C7',40.66,22.875,0,2)
def mindist():
 for k in [1,2]:
  ic='U'+str(k+3)
  for j in [1,2,3]:
   c=f'C{k*10+j}'
   for m,nn in [(1,[6,7,8,22]),(2,[1,2,3,21])]:
    print(c,m, np.round(pos(c,m),2).tolist(),round(min(q.distance(pad(c,m))for v,q in zip(a[ic]['pads'],pads[ic]) if int(v['padNumber'])in nn),2))
 print([(r, np.round(gg[r].bounds,2).tolist()) for r in ('C12','U5','R12','R13','C14','C27','C21')])
if __name__=='__main__':p12();validate('p12');mindist()

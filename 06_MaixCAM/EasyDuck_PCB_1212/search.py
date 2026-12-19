from plan import *
import numpy as np
for r in ['RP1','RP2','RP3']:
 result=[];ox,oy,_,_=pos[r];target=[5,25,45][int(r[-1])-1]
 for l in ['T','B']:
  for ang in [0,90]:
   put(r,0,0,ang,l);g=geom[r];h=through[r];x,y=np.meshgrid(np.arange(max(2.9,target-11),min(60,target+16),.2),np.arange(2.9,44,.2));x=x.ravel();y=y.ravel();valid=x>0
   for q in [board.boundary,fan,*holes]+[geom[k] if pos[k][3]==l else through[k] for k in pos if k!=r and not through[k].is_empty or k!=r and pos[k][3]==l]:
    a,b,c,d=q.bounds;e,f,i,j=g.bounds
    if q is board.boundary or (c>62 and d>46):valid&=(x+e>.22)&(y+f>.22)&(x+i<62.4)&(y+j<45.9);continue
    valid&=(x+i<a-.23)|(x+e>c+.23)|(y+j<b-.23)|(y+f>d+.23)
   for k in pos:
    if k==r or pos[k][3]==l:continue
    a,b,c,d=geom[k].bounds;e,f,i,j=h.bounds;valid&=(x+i<a-.23)|(x+e>c+.23)|(y+j<b-.23)|(y+f>d+.23)
   for a,b in zip(x[valid],y[valid]):
    if board.buffer(-.2).contains(af.translate(g,a,b)):result.append((round(math.hypot(a-target,b-26),2),round(float(a),2),round(float(b),2),ang,l))
 print(r, sorted(result)[:3]);put(r,ox,oy,270)

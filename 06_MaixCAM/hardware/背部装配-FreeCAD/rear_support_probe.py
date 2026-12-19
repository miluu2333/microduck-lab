import numpy as np, sys
from pathlib import Path
root=Path(sys.argv[1]); dtype=np.dtype([('n','<f4',(3,)),('tri','<f4',(3,3)),('attr','<u2')]);
def load(path): return np.fromfile(path,dtype=dtype,offset=84)['tri'].astype(float)
def xhits(tri,y,z):
    a=tri[:,0]; b=tri[:,1]-a; c=tri[:,2]-a; d=b[:,1]*c[:,2]-b[:,2]*c[:,1]; sel=abs(d)>1e-9; a,b,c,d=a[sel],b[sel],c[sel],d[sel]; u=((y-a[:,1])*c[:,2]-(z-a[:,2])*c[:,1])/d; v=(b[:,1]*(z-a[:,2])-b[:,2]*(y-a[:,1]))/d; vals=np.sort((a[:,0]+b[:,0]*u+c[:,0]*v)[(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)]); return list(np.unique(np.round(vals,2)))
parts={i:load(next((root/'robot-parts').glob(i+'-*.stl'))) for i in ['002','010','012','016']}
for i,t in parts.items(): print(i,len(t),np.round(t.min((0,1)),2),np.round(t.max((0,1)),2))
for z in [84,88,92,96,99.073,103,109,115,125,135,145,151,155.551]:
 print(z,[(y,xhits(parts['010'],y,z)) for y in [19.5,20.54,21.5,22.5,23.5,24.5,25.5,26.5]])
for y in [19.5,21.5,23.5,25.5]:
 print('shell y',y,[(z, xhits(parts['002'],y,z),xhits(parts['016'],y,z)) for z in [88,92,96,99,105,145,151,155]])
for z in [76.5,77.5,78.5,79.5,80.5,83,86]:
 print(z,[(y,xhits(parts['010'],y,z),xhits(parts['012'],y,z)) for y in [-18,-15,-10,0,10,15,18]])
for z in [87,96,105,114,125]:
 print('Z',z,'mount',[(y,xhits(parts['010'],y,z),xhits(parts['012'],y,z)) for y in [-20,-17.5,-16,-13,13,16,17.5,20]])
for y in [17,19,21,23,25,27,29,31,33,35]:
 print('top',y,[(z,xhits(parts['010'],y,z),xhits(parts['016'],y,z),xhits(parts['002'],-y,z)) for z in [135,138,140,157,159,161,163]])

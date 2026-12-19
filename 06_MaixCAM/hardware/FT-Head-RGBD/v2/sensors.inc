def rod(x,y,z,t,r):return Part.makeCylinder(r,t,V(x,y,z),V(1,0,0))
def drill(form,locs):
 for y,z in locs:form=form.cut(rod(-10,y,z,40,1.1))
 return form
def ring(tag,x,y,z,t,r,col,grp):
 part(tag,drill(rod(x,y,z,t,r),[(y,z)]),col,grp)
def screw(i,y,z,start,length,gr=4):
 cyl('Pin'+str(i),start-length,y,z,length,1,'75828f',gr)
 h=rod(start,y,z,1.5,1.9)
 w=[V(start+.7,y+.86*math.cos(k*math.pi/3),z+.86*math.sin(k*math.pi/3)) for k in range(6)]
 part('Hex'+str(i),h.cut(Part.Face(Part.makePolygon(w+[w[0]])).extrude(V(1,0,0))),'c8d3df',gr)
def nut(i,x,y,z,g):
 w=[V(x,y+2.18*math.cos(k*math.pi/3),z+2.18*math.sin(k*math.pi/3)) for k in range(6)]
 form=Part.Face(Part.makePolygon(w+[w[0]])).extrude(V(1.6,0,0))
 part('Nut'+str(i),drill(form,[(y,z)]),'94a4ad',g)
for i,(y,z) in enumerate([(a,b) for a in [-30,30] for b in [-4.5,4.5]]):
 screw(i,y,z,8.2,12);nut(i,-2.9,y,z,1)
gc=[(-24.15,5),(-3.85,5)]
tf=[(1.85,17.85),(18.15,17.85)]
for i,(y,z) in enumerate(gc+tf,4):
 nut(i,4.4,y,z,2)
 ring('Shim'+str(i),8.2,y,z,.8,2.0,'c6d6dc',3)
 screw(i,y,z,10.2 if i<6 else 14.2,6 if i<6 else 12,5)
a=Part.makeBox(1.2,17,17,V(9,-22.5,-3.5))
for y,z in gc:
 a=a.fuse(rod(9,y,z,1.2,2.3)).fuse(Part.makeBox(1.2,3,4.6,V(9,y if y<-14 else y-3,z-2.3)))
part('RGB_PCB',drill(a,gc).removeSplitter(),'252b33',3)
rect('GCbase',10.2,-14,5,2.9,16.6,16.6,'22242b')
cyl('Lens',13.1,-14,5,5.1,7.2,'191d24')
cyl('Ring',18.2,-14,5,2.2,7.75,'343c47')
cyl('Bezel',20.4,-14,5,.5,7,'0c1220')
cyl('Glass',20.9,-14,5,.22,5.5,'153a5d')
cyl('Glass2',21.12,-14,5,.12,3.2,'091326')
rect('RibbonPort',7.7,-14,-2,1.3,14,2.6,'414656')
rect('Ribbon',-16,-14,-2,23.7,11.6,.25,'eca53a')
# PMOD upper and lower boards, standoffs, six pin pairs on rear lower edge
back=Part.makeBox(1.2,19,39,V(9,.5,-19.5))
upper=Part.makeBox(1.2,19.6,31.2,V(13,.2,-11.7))
for y in [.2,19.8]:upper=upper.cut(rod(12,y,-1,3,1.4))
part('PMOD_back',drill(back,tf),'1c2330',3)
part('PMOD_front',drill(upper,tf),'222c3b',3)
for i,(y,z) in enumerate(tf):
 ring('Column'+str(i),10.2,y,z,2.8,1.6,'b3bbc6',3)
rect('RX',14.2,10,8.1,2,9.6,10,'0b1120')
cyl('RXlens',16.2,10,8.1,1.65,2.3,'293244')
cyl('RXglass',17.85,10,8.1,.2,1.6,'10162c')
rect('TX',14.2,10,17.2,1.5,3.5,3.3,'f6ebce')
rect('DSP',14.2,10,-3.1,1.25,8,7.7,'444e60')
for i in range(6):
 for j in range(2):cyl('Pad%d_%d'%(i,j),10.2,10+(i-2.5)*2.54,-15.8+(j-.5)*2.54,.45,.78,'e2b766')
for sign in [-1,1]:
 for i in range(7):
  rect('Chip%s_%d'%('L' if sign<0 else 'R',i),14.2,10+sign*7,13.8-i*3.4,1,1.6,1.1,'c8c4af')
rect('PMOD_socket',-10,10,-15.8,19,16,6.4,'343846')


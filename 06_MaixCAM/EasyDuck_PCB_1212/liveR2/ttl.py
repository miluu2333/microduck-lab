from build import *
p=pinrows('ttlbase');t=docs[ttl];a=at(t);ids=[k for k,v in wires(ttl).items()if v[0][1]<=350 or v[0][:2]==v[0][2:]];ids+=[k for k,d in t['COMPONENT'].items()if (d['x'],-d['y'])in [(495,725),(745,265),(470,590),(470,490),(220,655),(370,675),(370,665),(745,305),(820,295),(775,350)] and not a[k].get('Designator')];print(len(ids));export('ttladj',ttl,[delete(ids),mod(p['U2']['primitiveId'],x=875,y=415),mod(p['U3']['primitiveId'],x=875,y=525)])
steps=[]
for j,k in enumerate(['LEFT','RIGHT','HEAD']):
 y=305+110*j
 for net,dy in [('DATA',10),('+7V4_'+k,0),('GND',-10)]:steps.append(wire(net,855,y+dy,790,y+dy))
for net,pts in [('+7V4_LEFT',[745,305,745,335]),('GND',[745,265,745,245]),('VCC5V0_SYS',[495,725,495,755]),('VCC5V0_SYS',[470,590,470,610]),('GND',[470,490,470,465]),('GND',[220,655,220,635]),('1Y',[370,675,330,675]),('2A',[370,665,330,665])]:steps.append(wire(net,*pts))
export('ttlw',ttl,steps)

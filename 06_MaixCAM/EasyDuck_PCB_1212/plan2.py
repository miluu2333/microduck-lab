from plan import *
removed='U8 J15 J16 J17 Q9 Q10 R298 R299 R300'.split()
for r in removed:
 for table in (geom,pos,pads,through):del table[r]
fp['SW1']=fp['U7'];parts['SW1']=parts['U7'].copy();parts['SW1']['Designator']='SW1';pages['SW1']='手动风扇';drefs['SW1']=drefs['U7']


put('SW1',40.55,37.14,0,'B')
put('RP2',29.7,43.21,90);put('RP3',52.4,43.21,90)
put('C31',44.65,33.96,0);put('C32',44.2,32.73,0,'B')
put('F3',50.25,28.9,0,'B')
put('C3',40.9,11.45,90,'T');put('D60',45.3,15.25,0,'B')
put('F1',10.8,25.9,0,'B');put('F2',23.3,25.9,0,'B')
for r,base,x,y,ang,side in [('F4','F1',14.3,16.3,90,'B'),('R20','R5',28.0,22.03,0,'B'),('R21','R5',4.6,27.5,0,'B'),('R22','R5',4.6,26.2,0,'B'),('R23','R5',24.8,29.3,0,'B'),('R24','R5',24.8,30.7,0,'B'),('R25','R5',45,27.3,0,'B'),('R26','R5',45,25.9,0,'B')]:
 fp[r]=fp[base];parts[r]={'Designator':r,'Manufacturer Part':'待选型','Value':'47 kΩ' if r=='R20' else '支路保险待核' if r=='F4' else '10 kΩ'};pages[r]='总开关与使能';drefs[r]='';put(r,x,y,ang,side)
parts['R6']=dict(parts['R6'],Value='220 kΩ',**{'Manufacturer Part':'0402 1% 待选'})
put('U10',34,26,180,'B');put('L4',39.2,26,0,'B')
if __name__=='__main__':
 check();print([(r,[round(t,1) for t in g.bounds])for r,g in geom.items()if r in ['C31','C32','SW1','U7','RP3','RP2','R25','C3','F4']]);

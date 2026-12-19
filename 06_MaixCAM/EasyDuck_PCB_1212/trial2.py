from plan import *
removed='U8 J15 J16 J17 Q9 Q10 R298 R299 R300'.split()
for r in removed:
 for table in (geom,pos,pads,through):del table[r]
fp['SW1']=fp['U7'];parts['SW1']=parts['U7'].copy();parts['SW1']['Designator']='SW1';pages['SW1']='手动风扇';drefs['SW1']=drefs['U7']
put('SW1',46,36.98,0,'B');check()
for x in [9,10,11,12,30,31,32,33,40,41,42,43,44,45,46,47,48,49,50,51,52,53]:
 put('SW1',x,37.14,0,'B');print(x,[r for r,g in geom.items() if r!='SW1' and (g.distance(geom['SW1']) if pos[r][3]=='B' else g.distance(through['SW1']))<.35],min(round(h.distance(geom['SW1']),2)for h in holes))

from p3 import *
def p4():
 setat(read('p3.json'));fix()
 center('C2',10.22,41.19,90,1)
 center('R28',11.22,32.27,270,1)
 center('C27',34.82,30.31,90,2)
def corner():
 center('C17',20.56,3.501,0,1)
def chooseaux():
 qset=['U10','L4','C4','C5','C6','C7','C8','C9','C18','C19','R5','R6','R19','R20']
 q=candidate_grid('C17',qset+['C17'],.1,[0,90],[1],(42.4,47.7,15.7,23.03))
 options=[]
 for x,y,d,l in q:
  center('C17',x,y,int(d),1)
  moved=[r for r in qset if min(p.distance(gg[r])for p in pads['C17'])<.41999]
  if moved:options.append((len(moved)+sum({'U10':4,'L4':2,'C9':2}.get(k,0)for k in moved),round(float(x),2),round(float(y),2),int(d),tuple(moved)))
 print('opts',len(q),len(options));seen=set()
 for row in sorted(options):
  if row[-1]not in seen and len(seen)<10:print(row);seen.add(row[-1])
def test():
 startup();p4();print(faults());display('p4');chooseaux()
if __name__=='__main__':test()

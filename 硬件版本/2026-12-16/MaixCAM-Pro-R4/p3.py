from p2 import *
def p3():
 p2()
 center('L2',19.63,34.04,180,1)
 put('U5',28.57,29.47,180,1)
 center('R12',26.73,25.24,180,1)
 center('R13',26.73,23.36,0,1)
 center('R28',11.15,33.86,90,1)
 center('C25',19.24,30.04,270,2)
 center('C20',24.31,26.15,90,1)
 center('R11',27.60,33.68,180,1)
 center('C23',30.82,33.68,0,1)
 center('C2',10.18,42.06,0,1)
 center('C17',20.56,3.501,0,1)
 center('RP1',20.73,10.501,180,2)
 center('C27',35.05,30.31,90,2)
def subs():
 z=satellites()
 for n in ['C20','R11','C23']:
  z[n]=dict(zone=(22,35,24,37),aim=[(1,('U5',10 if n!='C23'else 7),6)],side=1,layers=[1])
 return z
if __name__=='__main__':test('p3',subs,14,init=p3)

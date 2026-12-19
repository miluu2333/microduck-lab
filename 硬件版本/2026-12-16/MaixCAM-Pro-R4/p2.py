from satellites import *
def p2():
 p1()
 center('L1',14.90,21.545,180,2)
 center('R27',13.65,30.045,0,2)
 center('C24',16.4,38.035,0,2)
 center('RP1',20.73,10.48,180,2)
 center('C17',20.56,3.515,0,1)
 center('R10',25.63,30.65,0,2)
 center('C20',23.68,34.42,270,1)
 center('R11',26.28,33.74,180,1)
 center('C23',29.52,33.71,0,1)
if __name__=='__main__':test('p2',satellites,15,init=p2)

from p13 import *
def p14():
 p13()
 center('C27',35.18,30.31,0,2)
 center('C42',42.015,30.31,0,2)
 center('C43',48.85,30.31,0,2)
 center('R28',11.55,32.27,270,1)
 center('R12',27.69,23.96,180,1)
 center('C12',24.255,25.18,90,1)
def makeout():
 p14()
 assert not faults(),faults()
 assert all(loc[r]==old_orig[r]for r in fixed)
 validate('p14');mindist()
 save('goal76.json',{r:c for r,c in loc.items()if r not in fixed})
if __name__=='__main__':makeout()


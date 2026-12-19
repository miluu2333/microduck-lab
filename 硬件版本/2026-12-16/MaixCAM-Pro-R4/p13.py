from p12 import *
def p13():
 p12()
 center('C14',15.58,22.48,0,1)
 center('L2',19.79,33.965,180,1)
 for r in ['U5','C20','R11','C23','R12','R13','R23','R24','C21']:
  x,y,d,l=loc[r];put(r,x+.31,y,d,l)
 center('C12',24.255,24.77,270,1)
 center('R12',27.69,23.96,0,1)
 center('R13',27.69,22.12,0,1)
 center('C21',34.72,26.36,270,1)
 center('R28',11.62,32.27,270,1)
if __name__=='__main__':p13();validate('p13');mindist()

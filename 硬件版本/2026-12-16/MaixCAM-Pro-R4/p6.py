from p5 import *
def p6():
 p5()
 put('U4',23.80,27.69,180,2)
 center('R9',22.37,31.87,180,2)
 center('R10',25.63,31.87,0,2)
 center('R21',24.49,33.53,0,2)
 center('R22',26.83,33.53,0,2)
 for r,x,d in [('C10',21.56,90),('R8',23.388,270),('C13',25.23,270)]:
  center(r,x,22.79,d,2)
 center('R11',28.169,33.00,90,1)
 center('C23',30.012,33.00,90,1)
 center('C21',33.95,25.52,270,1)
 center('C22',29.56,31.35,270,2)
def t():
 p6()
 print(faults())
 print(assess())
 print([(r,np.round(pos(r,1),2).tolist(),np.round(pos(r,2),2).tolist())for r in ('C10','R8','C13','C20','R11','C23')])
 chooseaux()
 display('p6')
if __name__=='__main__':t()

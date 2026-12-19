from p4 import *
def p5():
 startup('sync-parts.json',read('target.json'))
 put('U4',23.80,27.47,180,2)
 center('R9',22.37,31.67,180,2)
 center('R10',25.63,31.67,0,2)
 center('R21',24.09,33.30,0,2)
 center('R22',26.41,33.30,0,2)
 center('C10',21.560,22.58,90,2)
 center('R8',23.388,22.58,90,2)
 center('C13',25.23,22.58,90,2)
 put('U5',28.57,28.125,180,1)
 center('C20',26.341,33.00,270,1)
 center('R11',28.169,33.00,270,1)
 center('C23',30.012,33.00,270,1)
 center('R12',26.73,23.96,180,1)
 center('R13',26.73,22.12,0,1)
 center('R23',29.52,24.12,0,1)
 center('R24',29.52,22.64,0,1)
def ttest():
 p5()
 for r in ['R11','R8','C13','C23','C10','C20']:
  print(r,list(pos(r,1)),list(pos(r,2)))
 print(faults());print(assess());display('p5')
 center('C17',30.1,41.8,0,1)
 print(faults())
if __name__=='__main__':ttest()


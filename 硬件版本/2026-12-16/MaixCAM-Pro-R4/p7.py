from p6 import *
def p7():
 p6()
 center('C24',16.40,38.225,0,2)
 center('R21',24.41,33.53,0,2)
 center('R22',26.74,33.53,0,2)
 center('C22',29.69,31.35,270,2)
 center('C17',33.66,24.60,0,1)
def zset():
 v=satellites()
 for r in ['R21','R22','R23','R24']:del v[r]
 for k in v:v[k].update(flip=10)
 return v
def check():
 p7()
 print(faults())
 print({r:gg[r].bounds for r in ('C24','C10','R8','C13','R22','C22','C27','C21')})
 if packs(zset(),9,saveas='p7'):
  display('p7');print(assess())
if __name__=='__main__':check()

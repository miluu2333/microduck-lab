from testpack import *
def bank():
 for n in range(3):
  center(['C17','C40','C41'][n],33.95+6.85*n,24.60,0,1)
  center(['C27','C42','C43'][n],34.96+6.88*n,30.34,0,2)
def alt(n=0):
 v7()
 bank()
 # upper and lower input cap pairs folded around corners
 center('L1',14.92,29.2,180,2)
 put('U4',23.86,29.51,180,2)
 center('R9',22.30,33.74,180,2)
 center('R10',25.6,33.74,0,2)
 center('R21',28.45,33.65,0,2)
 center('R22',30.88,33.65,180,2)
 center('C10',21.65,24.43,90,2)
 center('R8',24.16,25.27,180,2)
 center('C13',27.46,25.24,0,2)
 center('C11',29.25,29.34,90,2)
 center('C12',28.16,22.40,0,2)
 center('L2',14.73,23.0,180,1)
 put('U5',23.90,25.80,180,1)
 center('R12',22.0,21.41,180,1)
 center('R13',22.0,19.59,180,1)
 center('R23',25,21.92,0,1)
 center('R24',27.44,21.92,180,1)
 center('C20',21.52,30.80,270,1)
 center('R11',24.00,30.07,180,1)
 center('C23',27.33,30.07,0,1)
 center('C21',29.46,25.96,270,1)
 center('C22',30.19,32.95,0,1)
 if n:
  for r in ['U5','L2','R12','R13','R23','R24','C20','R11','C23','C21','C22']:
   x,y,d,l=loc[r]
   put(r,x+n,y,d,l)
def flex():
 z=big()
 for r in [*added,'C17','C27']:del z[r]
 return z
if __name__=='__main__':
 startup();alt();z=flex()
 print('open issues',faults(set(loc)-set(z)))
 for x in ['C14','RP1']:spans(x,z)
 display('st',set(loc)-set(z))
 s=packs(z,15,saveas='st1')
 if s:display('st1')

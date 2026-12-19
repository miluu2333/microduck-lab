from layout4 import *
def main(tag='draft',variant=0):
 startup();fix()
 # Buck A, PCB bottom. 
 center('L1',14.99,23.73,180,2)
 put('U4',23.97,26.25,180,2)
 center('R27',13.93,32.43,0,2)
 center('C14',16.41,40.75,0,2)
 center('C15',19.70,32.18,270,2)
 center('C2',18.66,13.50,0,2)
 center('C10',21.64,21.22,90,2)
 center('R8',24.25,22.1,180,2)
 center('C13',27.58,22.1,0,2)
 center('C11',29.55,25.98,90,2)
 center('C12',33.30,25.98,90,2)
 center('R9',22.27,30.54,180,2)
 center('R10',22.27,32.38,180,2)
 center('R21',25.17,30.45,0,2)
 center('R22',25.17,32,0,2)
 # Buck B, PCB top.
 center('L2',19.72,34.13,180,1)
 put('U5',28.68,30.04,180,1)
 center('R28',11.15,34.20,90,1)
 center('C24',16.67,22.70,0,1)
 center('C25',9.91,23.25,90,1)
 center('C20',24.8,26.16,0,1)
 center('R11',24.8,24.30,180,1)
 center('C23',28.34,34.35,0,1)
 center('C21',34.20,30.65,270,1)
 center('C22',37.87,30.65,270,1)
 center('R12',27.16,25.73,180,1)
 center('R13',27.16,23.90,0,1)
 center('R23',30.15,25.93,0,1)
 center('R24',30.15,24.37,0,1)
 # Trimmers
 center('RP1',19.30,10.74,0,1)
 center('RP2',30.88,41.55,90,1)
 # Input
 for r,x,y,d,l in [('C17',37.2,24.84,180,2),('C40',44.1,24.84,180,1),('C41',51,24.84,180,1),
   ('C27',42.6,30.12,180,2),('C42',49.48,30.12,180,2),('C43',56.4,30.12,180,1)]:
  center(r,x,y,d,l)
 for r,x,y in [('F1',48,43.46),('F2',48,39.44),('F4',57,43.46)]:
  center(r,x,y,180,1)
 if variant:variant()
 print(faults())
 print({r:[(k,v[0]) for k,v in q.items() if k in ('SW','L-R','L-Cout','C13','trim','BST','R-Cbst','FB')] for r,q in assess().items()})
 if tag:display(tag)
if __name__=='__main__':main()

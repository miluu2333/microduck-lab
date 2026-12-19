from pair import *
def p1():
 sb()
 center('C14',15.58,22.48,0,1)
 center('L2',17.06,33.97,180,1)
 put('U5',26.0,29.50,180,1)
 center('R28',12.68,42.61,0,1)
 center('C25',10.15,33.12,270,1)
 center('C20',23.42,34.22,270,1)
 center('R11',26,33.84,180,1)
 center('C23',29.23,33.84,0,1)
 center('C10',21.6,21.49,90,2)
 center('R8',24.25,22.07,180,2)
 center('C13',27.6,22.07,0,2)
 center('C2',27.48,41.92,0,1)
 center('R9',22.37,30.65,180,2)
 center('R10',22.37,32.54,0,2)
 center('R12',24.13,25.31,180,1)
 center('R13',24.13,23.43,0,1)
def satellites(hi=False,slots=()):
 z={}
 for n,core in [(1,'U4'),(2,'U5')]:
  s=2 if n==1 else 1
  for k in [1,2]:
   r='C'+str(10*n+k)
   z[r]=dict(zone=(21,38,21,35),aim=[(1,(core,7),5)],side=s,flip=20)
  for k in range(2):
   r='R'+str(19+n*2+k)
   z[r]=dict(zone=(21,36,21,36),aim=[(1,(core,19),2)],side=s,flip=6,angles=[0,90])
  if hi:
   for r,pin in [('R'+str(5+n*3),10),('C'+str(n*10),12),('C'+str(n*10+3),7)]:
    z[r]=dict(zone=(19,34,20,36),aim=[(1,(core,pin),9)],side=s,layers=[s])
 if slots:
  for r in slots: z[r]=dict(zone=(32,49,23,31),aim=[(1,('U4' if r in ['C17','C40','C41']else 'U5',7),1)],side=loc[r][3],angles=[0,270])
 return z
def test(kind,s,secs=10,conf=None,init=p1):
 startup();init()
 z=s()
 if conf:conf(z)
 issues=faults(set(loc)-set(z));print('base:',issues,flush=True)
 ret=packs(z,secs,saveas=kind)
 if ret:
  display(kind);print(assess())
 return ret
if __name__=='__main__':test('p1',satellites,10)

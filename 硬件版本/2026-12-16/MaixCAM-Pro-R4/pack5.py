from pack4 import *
def sites():
 z=wanted()
 for r in z:
  if r.startswith('C'):
   z[r].update(zone=(8,55,3,43),flip=0)
 z['C15']=dict(zone=(6.5,21.5,7,32),aim=[(1,('L1',2),5)],side=2,flip=10)
 z['C2']=dict(zone=(6,22,5,44),aim=[(1,('R27',2),1),(1,('J4',1),1)])
 return z
def v6():
 v5()
 center('F4',38.92,40.08,180,1)
def testpick(kind,ncap=3,timecap=8):
 startup()
 v6()
 z=sites()
 for r in set(['C40','C41','C42','C43'])-set(['C40','C42','C41','C43'][:(ncap-1)*2]):
  del a[r],gg[r],pads[r],loc[r],z[r]
 print(faults(set(loc)-set(z)))
 s=packs(z,timecap,saveas=kind)
 if s:display(kind)
if __name__=='__main__':testpick('t6',int(sys.argv[1])if len(sys.argv)>1 else 3,15)

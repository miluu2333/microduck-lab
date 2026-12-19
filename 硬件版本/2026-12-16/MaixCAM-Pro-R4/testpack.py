from choices import *
def big():
 z=sites()
 for r in ['C14','C24']:
  idx=int(r[1])
  z[r]=dict(zone=(10,26,10,42),aim=[(1,('L'+str(idx),2),5)],side=(2 if r=='C14'else 1),flip=10)
 for r in ['R27','R28']:
  idx=int(r[-1])-6
  z[r]=dict(zone=(8.6,26,10,42),aim=[(1,('L'+str(idx),2),6),(0,('U'+str(idx+3),17),1)],side=(2 if r=='R27'else 1),flip=5)
 z['C25']=dict(zone=(8.8,25,10,42),aim=[(1,('L2',2),4)],side=1,flip=3)
 return z
def solve(tag,n=3,secs=12,conf=None):
 startup()
 v7()
 z=big()
 for r in set(['C40','C41','C42','C43'])-set(['C40','C42','C41','C43'][:(n-1)*2]):
  del a[r],gg[r],pads[r],loc[r],z[r]
 if conf:conf(z)
 print('prior conflicts',faults(set(loc)-set(z)),flush=True)
 s=packs(z,secs,saveas=tag)
 if s:display(tag)
if __name__=='__main__':solve('t8',int(sys.argv[1])if len(sys.argv)>1 else 3,22)

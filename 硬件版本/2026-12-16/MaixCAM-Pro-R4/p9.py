from p8 import *
def p9():
 p8();setat(read('p8.json'))
 center('C21',33.987,26.60,270,1)
 center('C11',29.43,25.80,90,2)
 center('C12',34.05,24.56,0,2)
 center('C7',40.86,22.47,180,2)
 center('C8',44.92,23.17,180,2)
def distances():
 for k in (1,2):
  U=f'U{k+3}';L=f'L{k}'
  print('switch min gap',U,[(m['padNumber'],round(q.distance(pad(L,1)),3))for m,q in zip(a[U]['pads'],pads[U]) if m['net'].startswith('SW_')])
 for r in ['C5','C4','C6','C7','C8','C9','C19','R6','R19','R5','R20','C18']:
  print(r,[(m['net'],np.round(q.centroid.coords[0],1).tolist())for m,q in zip(a[r]['pads'],pads[r])])
def review():
 p9()
 print(faults())
 display('p9')
 distances()
 assembly()
if __name__=='__main__':review()

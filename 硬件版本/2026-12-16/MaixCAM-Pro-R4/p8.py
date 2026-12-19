from p7 import *
def p8():
 p7()
 put('U4',23.80,27.56,180,2)
 center('R9',22.37,31.72,180,2)
 center('R10',25.63,31.72,0,2)
 center('R21',24.47,33.41,0,2)
 center('R22',26.79,33.41,0,2)
 center('C24',16.4,38.04,0,2)
 center('R8',23.388,22.715,270,2)
 center('C10',21.560,22.635,90,2)
 center('C13',25.968,23.27,0,2)
 center('C22',29.715,31.35,270,2)
 center('C27',34.95,30.31,0,2)
 center('C42',41.79,30.31,0,2)
 center('C43',48.63,30.31,0,2)
 center('C21',34.90,27.40,0,1)
 center('C17',42.65,17.65,270,1)
 center('C12',33.70,24.42,0,2)
def aux1(x=46.10,y=17.68):
 center('U10',x,y,180,2)
 center('L4',46.6,13.09,0,2)
def at(z,deg=0,x=None,y=None):
 old=loc[z]
 center(z,old[0]if x is None else x,old[1]if y is None else y,deg,old[3])
def auxz():
 base=['C3','C4','C5','C6','C7','C8','C9','C18','C19','R5','R6','R19','R20']
 target={'C4':[(1,('U10',6),8),(0,('L4',1),3)], 'C5':[(1,('U10',3),6),(0,('L4',2),1)],'C6':[(1,('L4',2),1)],'C19':[(1,('L4',2),3)],'R19':[(1,('U10',3),4)],'R6':[(1,('U10',3),6)],'R5':[(1,('U10',5),1)],'R20':[(1,('U10',4),4)],'C18':[(1,('U10',4),3)],'C7':[(2,('U10',5),2)],'C8':[(2,('U10',5),2)],'C9':[(2,('U10',5),5)]}
 return {k:dict(zone=(40,50,10.5,25),side=2,layers=[2],aim=v) for k,v in target.items()}
def check():
 p8();aux1()
 print(faults());print(faults(set(loc)-set(auxz())));print(assess());display('p80')
 if packs(auxz(),12,saveas='p8',acc=20):
  display('p8');print(assess())
if __name__=='__main__':check()

from switch9 import *
def ctrl():
 d=items('saved9',p);u=d['U7'];sw=d['SW1']
 assert u['supplierId']=='C431548'and u['rotation']==90 and sw['supplierId']=='C2884789'
 assert wires(p,'saved9')==wires(p,'pre9')
 pl=book(p,'ctrl9')
 push(pl,'component.modify',primitiveId=u['primitiveId'],preserveInstance=True,patch=dict(x=805,y=720,rotation=270))
 ids=[k for k,v in wires(p,'saved9').items()if v in ([840,530,765,530],[865,540,765,540])]
 assert len(ids)==2
 push(pl,'primitives.delete',primitiveIds=ids)
 push(pl,'component.replace',primitiveId=sw['primitiveId'],deviceUuid=dev['deviceUuid'],deviceLibraryUuid=dev['deviceLibraryUuid'])
 save('ctrl9.book.json',pl)
if __name__=='__main__':ctrl()

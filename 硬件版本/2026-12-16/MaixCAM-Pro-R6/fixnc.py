from match import *
def nc(p,prior,tag):
 z=items(prior,p);n=int(p=='b')
 r=f'U{4+n}';temp=f'U640{4+n}'
 assert all(temp not in str(x['rows'])for x in archive('entry').values()if x['kind']=='SCH_PAGE')
 u=z[r];assert u['primitiveId']==items('base',p)[r]['primitiveId'] and u['supplierId']=='C7420591'
 assert not next(t for t in u['pins']if t['pinNumber']=='19')['noConnected']
 pl=book(p,tag)
 push(pl,'component.modify',primitiveId=u['primitiveId'],patch=dict(designator=temp))
 push(pl,'pin.set_no_connect',designator=temp,pins=['19'],noConnected=True)
 push(pl,'component.modify',primitiveId=u['primitiveId'],patch=dict(designator=r))
 save(tag+'.book.json',pl)
if __name__=='__main__':nc(*sys.argv[1:])

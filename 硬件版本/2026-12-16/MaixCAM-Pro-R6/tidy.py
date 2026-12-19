from checkpic import *
def tidy(p,prior,tag):
 n=int(p=='b');s=['LEFT','RIGHT'][n]
 z=items(prior,p);c=z[f'R{10+n*3}'];d=cp(prior,p)['result'];pl=book(p,tag)
 assert xy(c)=={'1':(850,220),'2':(850,260)}
 ids={t['primitiveId']for t in d['wires']if t['net']in ('TRIM_'+s,'FB_'+s)or t['rawLine']==[850,190,850,220]}
 assert len(ids)==3
 g=[t['primitiveId']for t in d['components']if t['x']==850 and t['y']==190 and t['net']=='GND'];assert len(g)==1
 push(pl,'primitives.delete',primitiveIds=sorted(ids)+g)
 push(pl,'component.modify',primitiveId=c['primitiveId'],preserveInstance=True,patch=dict(x=850,y=255,rotation=90))
 push(pl,'netflag.create',x=850,y=225,net='GND',rotation=0,kind='ground')
 def w(pts,name=None):push(pl,'wire.create',points=pts,**(dict(net=name+'_'+s)if name else {}))
 w([[775,355],[850,355]],'TRIM')
 w([[830,315],[775,315],[775,355]])
 w([[850,335],[850,355]])
 w([[850,370],[850,355]])
 w([[570,435],[700,435],[700,285],[850,285]],'FB')
 w([[850,295],[850,285]])
 w([[850,275],[850,285]])
 w([[850,235],[850,225]])
 save(tag+'.book.json',pl)
if __name__=='__main__':tidy(*sys.argv[1:])

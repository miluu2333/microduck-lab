from power4 import *
k=sys.argv[1];c=groupby(k,'out-{}-list.json')
z=read(f'rewrite-{k}.json')
z['meta']['name']='polar_restored'+k
z['steps']=[]
for r in sorted(set(c)&set(added)):
 t=c[r]
 assert t['rotation']==90 and t['supplierId']=='C48970398'
 z['steps'].append(dict(id='restore'+r,action='schematic.component.modify',payload=dict(primitiveId=t['primitiveId'],preserveInstance=True,patch={'rotation':270,'x':t['x'],'y':t['y']})))
assert len(z['steps'])==2
save('polar-'+k+'.json',z)
b=read('rewrite-b.json')
for step in b['steps']:
 if step['action'].endswith('.place'):step['payload']['rotation']=90
save('rewrite-b.json',b)

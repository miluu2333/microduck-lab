from prepare import *
import sys,zipfile,hashlib
sys.path.insert(0,'../MaixCAM-Pro-R2/交付/核对数据')
from scope_compare import read_export
x,y=[read_export(f)['docs'] for f in ['before.epro2','MaixCAM_Pro_R3.epro2']]
assert x.keys()==y.keys()
diff={k:[r for r in v['rows'].keys()|y[k]['rows'].keys() if v['rows'].get(r)!=y[k]['rows'].get(r)] for k,v in x.items() if v['sha256']!=y[k]['sha256']}
id='23c5256d99aa8861'
assert set(diff)=={id,'31f5d04248f75875'} and len(diff[id])==3
print([(k,str(y[id]['rows'][k])[:130]) for k in diff[id]])
def track(c):
 return {l['primitiveId']:(l['net'],l['layer'],l['lineWidth'],l['locked'],sorted((round(l[i+'X'],4),round(l[i+'Y'],4))for i in ['start','end']))for l in c['lines']}
a=read('pre.json')
for pth in ['round1.json','round2.json','final.json']:
 b=read(pth)
 assert track(a['copper'])==track(b['copper'])
 assert all(a['copper'][k]==b['copper'][k] for k in ['vias','arcs','regions','fills','pours'])
 assert a['outline']==b['outline']
 assert [(c['designator'],c['layer'],c['x'],c['y'],c['rotation']) for c in a['components']]==[(c['designator'],c['layer'],c['x'],c['y'],c['rotation']) for c in b['components']]
 assert nets(b,True)=={**p,**{(r,'2'):p[j,'1'] for r,j in branch.items()}}
 assert all(nets(b,True)[k]==v for k,v in nets(read('bus2.json')['result']).items())
assert hashlib.sha256(pathlib.Path('MaixCAM_Pro_R3.epro2').read_bytes()).hexdigest()==read('archived.json')['result']['sha256']
save('scope.json',diff)
print('ALL PASS')



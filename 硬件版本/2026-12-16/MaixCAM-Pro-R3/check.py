from prepare import *
import sys
a=read('pre.json'); b=read(sys.argv[1])
def xy(t):return {c['designator']:(c['x'],c['y'],c['rotation'],c['layer']) for c in t['components']}
pa=nets(a,True);pb=nets(b,True)
print('delta',[(k,pa.get(k),v)for k,v in pb.items() if pa.get(k)!=v][:15])
print('geometry',xy(a)==xy(b),a['outline']==b['outline'],len(pb),len(pa),len(b['copper']['lines']),len(b['copper']['vias']))
assert xy(a)==xy(b) and a['outline']==b['outline'] and len(xy(b))==92
assert pb=={**pa,**{(r,'2'):pa[j,'1'] for r,j in branch.items()}}
assert all(pb[k]==v for k,v in nets(read('bus2.json')['result']).items())
assert all(a['copper'][k]==b['copper'][k] for k in ['lines','vias','pours','regions','fills'])
print('PASS')

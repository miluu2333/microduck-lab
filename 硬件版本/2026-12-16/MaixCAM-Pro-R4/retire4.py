from verify_sch import *
sys.path.insert(0,str(r2/'交付/核对数据'))
from scope_compare import read_export
import hashlib
for path,name in [('before.epro2','backup.json'),('rails-before-reduction.epro2','before-reduction.json')]:
 rec=read(name)['result']
 assert rec['uuid']==p and rec['zipIntegrityVerified'] and hashlib.sha256(Path(path).read_bytes()).hexdigest()==rec['sha256']
old,current=[read_export(n)['docs'] for n in ['before.epro2','rails-before-reduction.epro2']]
assert set(old)==set(current)
assert {k for k in old if old[k]['sha256']!=current[k]['sha256']}=={pages[k]for k in ('a','b','bus')}
k=pages['c'];doc=current[k]
assert doc['meta']['schematic']==fifth and doc['meta']['title']=='7V4 头颈 · NDP23A5QB'
assert set(groupby('c'))==gone
assert {json.loads(r)[1]for r in doc['rows'] if json.loads(r)[0]=='COMPONENT'}=={c['primitiveId']for c in readc('c')}
assert {json.loads(r)[1]for r in doc['rows'] if json.loads(r)[0]=='WIRE'}=={w['primitiveId']for w in read('s-c.json')['result']['wires']}
assert len([q for q in read('docs-before-reduction.json')['documents']if q['uuid']==k and q['parent']==fifth and q['name']==doc['meta']['title']])==1
verify_net('post-bus-net.json',['a','b','bus'])
print('ready',k,'only',sorted(gone))


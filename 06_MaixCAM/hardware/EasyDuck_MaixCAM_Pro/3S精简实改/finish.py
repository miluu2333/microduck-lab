from mod import *
def snap(n,*a,doc):
 s=run(*a,doc=doc);(D/n).write_text(s,encoding='utf8');return json.loads(s)['result']
x=snap('io-after.json','sch','read',doc=I);print('remain',[c['designator'] for c in x['components'] if c.get('designator')]);exec((D/'mod.py').read_text(encoding='utf-8-sig').split("\n run('doc','open',B);")[-1].strip())

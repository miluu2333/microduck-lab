from build import *
import subprocess,time
proj='a4b16487bf9f45ee9432eb75375280d4'
def ee(args,fn,doc=None):
 c=[str(Path.home()/'.local/bin/easyeda.exe'),*args,'--project',proj]+(['--doc',doc] if doc else [])
 t=subprocess.run(c,stdout=subprocess.PIPE,stderr=subprocess.PIPE);Path('R3/'+fn+'.json').write_bytes(t.stdout);msg=t.stderr.decode('utf8','replace');
 try:d=json.loads(t.stdout)
 except:print(msg[:350],t.stdout[:230]);raise
 if not d.get('ok') or t.returncode:print(msg[:300],d.get('error'),flush=True);raise RuntimeError(fn)
 if doc and d.get('context',{}).get('documentUuid') not in [None,doc]:raise RuntimeError('document changed')
 return d['result']
def run(n,u,start=0):
 p=json.loads(Path('R3/'+n+'.json').read_text(encoding='utf8'));assert p['meta']['doc']==u and p['meta']['project']==proj
 assert ee(['project','doc'],n+'active')['uuid']==u
 for j,st in enumerate(p['steps'][start:],start):
  k=st['action'];q=st['payload'];args=['call',k,'--payload',json.dumps(q,separators=(',',':'),ensure_ascii=False)]
  if k=='schematic.primitives.delete':args=['sch','prim-delete','--ids',','.join(q['primitiveIds'])]
  print(n,j,k,flush=True);ee(args,n+'_'+str(j),u)
if __name__=='__main__':
 p=json.load(open('R3/h3edit.json'));steps=[(v['action'][10:],v['payload']) for v in p['steps'][:-1]];steps[0][1]['primitiveIds']+=['5a65aa5f1ac1df57','413d80cdedf3f6a9'];steps+=[wire('GND',330,575,290,575),wire('GND',370,575,410,575)];steps=[wire('VCC5V0_SYS',340,385,270,385),wire('GND',340,375,270,375)]+steps;export('R3/headerpins',h2,steps)

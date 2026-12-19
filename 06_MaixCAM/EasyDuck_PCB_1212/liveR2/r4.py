from build import *
import subprocess,math,sys
proj='a4b16487bf9f45ee9432eb75375280d4';root=Path('R4');exe=str(Path.home()/'.local/bin/easyeda.exe');schem='636d09b6eb6b3afe';board4='84cc7b8d57804511';hdr,ser,pwr,dist,del1,del2='769163aea0ac068d 85c068161bf47bfa 896e85b9652de289 af6c8cdf80fb5ae9 0f8c224977c7165e 41e2f1a0d8abd394'.split();allowed=[hdr,ser,pwr,dist,del1,del2,board4];src=get('R4/copysrc.epro2');assert all(src[k]['META']['META']['schematic']==schem for k in allowed[:-1]);assert not set(allowed)&set(pages)
def read(n):return load('R4/'+n)
def execute(args,n,u=None):
 if u:assert u in allowed
 z=subprocess.run([exe,*args,'--project',proj]+(['--doc',u] if u else []),capture_output=True);(root/(n+'.json')).write_bytes(z.stdout)
 try:j=json.loads(z.stdout)
 except:print(z.stderr.decode(errors='replace')[-350:]);raise
 if z.returncode or not j.get('ok'):print(j.get('error'),z.stderr.decode(errors='replace')[-230:]);raise RuntimeError(n)
 if u:assert j.get('context',{}).get('documentUuid')in [u,None]
 return j['result']
def active(u):assert u in allowed and execute(['project','doc'],'active4')['uuid']==u
def snapshot(n,u):
 active(u);res=execute(['sch','list','--include-pins','--include-wires','--include-bbox'],n);assert json.load(open(root/(n+'.json')))['context']['documentUuid']==u;return res
def recipe(n,u,steps):
 assert u in allowed and steps
 data=dict(version=1,meta=dict(name=n,project=proj,doc=u),steps=[dict(id='op'+str(j+1),action=k if k.startswith('pcb.')else 'schematic.'+k,payload=v) for j,(k,v) in enumerate(steps)]);(root/(n+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
def go(n,u,steps):
 recipe(n,u,steps);active(u);cmd=[exe,'apply',str(root/(n+'.json')),'--project',proj,'--doc',u];z=subprocess.run(cmd+['--dry-run'],capture_output=True);(root/(n+'.plan')).write_bytes(z.stdout);assert not z.returncode,z.stderr;print('applying',n,len(steps),flush=True);subprocess.run(cmd+['--yes','--quiet'],check=True)
lib={c['lcsc']:c for n in ['parts','f7','jp','msk','l4']for c in read(n)['components'] if c.get('lcsc')}
def add4(code,ref,x,y,rot=0):
 c=lib[code];assert len(c['uuid'])==32;return ('component.place',dict(libraryUuid=c['libraryUuid'],uuid=c['uuid'],x=x,y=y,designator=ref,rotation=rot))
def show4(n,refs=[]):
 for m in read(n)['components']:
  if m.get('designator')and (not refs or m['designator']in refs):print(m['designator'],m['primitiveId'],m['supplierId'],m['x'],m['y'],[(p['pinNumber'],p['pinName'],round(p['x']),round(p['y']),p['rotation'],p.get('net'))for p in m['pins']])
if __name__=='__main__':
 active(dist);assert read('cleardry')['dryRun'] and read('cleardry')['deleted']['components']==18
 go('strip',dist,[('page.clear',dict(preserveSheet=True))]);t=snapshot('stripped',dist);assert not any(c.get('designator')for c in t['components']);
 st=[add4('C53373776','J6',170,685),add4('C22435662','U7',455,685),add4('C25744','R8',675,685),add4('C2906981','R9',905,685)]
 for j,y in enumerate([540,410,280,150]):
  st+=[add4('C42412319','Q'+str(j+1),300,y)]
  if j<3:st+=[add4('C99548','F'+str(j+1),610,y),add4('C86485','J'+str(15+j),955,y)];
 go('distribute',dist,st);snapshot('partsplaced',dist);show4('partsplaced',['J6','U7','Q1','F1','J15','R8','R9'])

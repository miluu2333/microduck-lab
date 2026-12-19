import json,subprocess,pathlib
D=pathlib.Path.cwd(); E=pathlib.Path.home()/'.local/bin/easyeda.exe'; P='a4b16487bf9f45ee9432eb75375280d4'; W='c638b22d-c58f-4274-98ad-deb81a2757db'; I='1f1beee7d10234d3'; B='23c5256d99aa8861'; S='31f5d04248f75875'; targets=set('J12 J13 U3 R7 C5 C6 C7 C8 C9'.split())
def run(*args,doc=None):
 c=[str(E),*args,'--window',W]+(['--doc',doc] if doc else []); r=subprocess.run(c,encoding='utf8',errors='replace',capture_output=True,timeout=125); print(' '.join(args[:2]),r.returncode,(r.stderr or r.stdout)[:180],flush=True); assert not r.returncode,r.stdout[-700:]+r.stderr[-700:];return r.stdout
def load(n):return json.loads((D/n).read_text(encoding='utf-8-sig'))
if __name__=='__main__':
 x=load('io.json')['result']; cs=x['components']; pick=[c for c in cs if c.get('designator') in targets]; assert len(pick)==9
 pts={(p['x'],p['y']) for c in pick for p in c['pins']}; ids={c['primitiveId'] for c in pick}; old=-1
 while old!=len(pts):
  old=len(pts)
  for w in x['wires']:
   ends={(w['x0'],w['y0']),(w['x1'],w['y1'])};
   if ends&pts: pts.update(ends);ids.add(w['primitiveId'])
 for c in cs:
  if c.get('designator') and c not in pick:assert not any((p['x'],p['y']) in pts for p in c['pins'])
  if c['componentType'] in ('netflag','netport') and ((c['x'],c['y']) in pts or c['net'].startswith(('USB_','MAG_'))):ids.add(c['primitiveId'])
 run('sch','prim-delete','--ids',','.join(sorted(ids)),doc=I);run('sch','save',doc=I);run('sch','page-rename','--page',I,'--name','外接 ToF · UART2预留 · 舵机方向',doc=I)
 run('doc','open',B);run('pcb','dump','--out',str(D/'pcb-before.json'),'--include-copper',doc=B); b=load('pcb-before.json');sel=[c for c in b['components'] if c['designator'] in targets]; assert len(sel)==9;run('pcb','delete','--ids',','.join(c['primitiveId'] for c in sel),doc=B);run('pcb','save',doc=B);run('pcb','dump','--out',str(D/'pcb-after.json'),doc=B)

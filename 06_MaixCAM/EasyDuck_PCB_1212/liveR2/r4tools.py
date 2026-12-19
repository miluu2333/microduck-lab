from r4 import *
def switch(u):
 assert u in allowed
 z=subprocess.run([exe,'doc','open',u,'--project',proj]);active(u)
def save(u,n):
 assert execute(['sch','save'],n+'save',u)['saved'];print(n,'saved',flush=True)
def titles():return {m['uuid']:m for m in execute(['sch','pages'],'titlecheck')['pages'] if m['parentSchematicUuid']==schem}
def check(n,u):
 active(u);t=execute(['sch','read'],n);print(n,t['componentCount'],t.get('floatingPins'),[(k['level'],k['type'])for k in t['check']['findings']][:4],flush=True);return {p:m['net'] for m in t['nets'] for p in m['pins']}
def applysteps(n,u,steps):
 recipe(n,u,steps);active(u);cmd=[exe,'apply',str(root/(n+'.json')),'--project',proj,'--doc',u];z=subprocess.run(cmd+['--dry-run'],capture_output=True);(root/(n+'.plan')).write_bytes(z.stdout);assert not z.returncode,z.stderr
 for j,(k,p) in enumerate(steps):
  args=['call','schematic.'+k,'--payload',json.dumps(p,separators=(',',':'),ensure_ascii=False)]
  if k=='primitives.delete':args=['sch','prim-delete','--ids',','.join(p['primitiveIds'])]
  print(n,j,k,flush=True);execute(args,n+'_'+str(j),u)
if __name__=='__main__':
 active(dist);save(dist,'d0');ts=titles();assert set(ts)==set(allowed[:-1]);print(list(ts));
 go('retire2',dist,[('page.delete',{'pageUuid':u}) for u in [del1,del2]])
 print(titles())

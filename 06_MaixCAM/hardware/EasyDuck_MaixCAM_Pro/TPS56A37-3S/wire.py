from draw import *
def plan(i):
 n=N[i];v='+7V4_'+n; vin='VIN_'+n;fb='FB_'+n; sw='SW_'+n;b='BST_'+n;m='MODE_'+n;ss='SS_'+n;g='GND'; bat='VBAT_3S';w=[]; flags=[]
 def wire(net,*pts):w.append((net,pts))
 def flag(net,x,y,k='power'):flags.append((net,x,y,k))
 def label(net,start,end,k='power'):wire(net,start,end);flag(net,*end,k)
 label(bat,(670,650),(625,650));wire(vin,(710,650),(740,650),(740,620),(785,620),(860,620),(935,620));wire(vin,(545,480),(585,480),(585,605),(740,605),(740,620));
 for x in [805,880,955]:wire(vin,(x,585),(x-20,585),(x-20,620))
 for x in [845,920,995]:wire(g,(x,585),(x+10,585),(x+10,555))
 wire(g,(855,555),(930,555),(1005,555),(1005,540));flag(g,1005,540,'ground')
 wire(m,(545,500),(565,500),(565,550),(645,550));label(g,(685,550),(710,550),'ground');label(g,(545,490),(555,490),'ground');label(g,(455,480),(430,480),'ground');
 wire(sw,(545,460),(590,460),(590,395),(690,395),(720,395));wire(b,(545,470),(610,470),(610,430),(630,430));wire(sw,(670,430),(690,430),(690,395));wire(v,(760,395),(790,395),(880,395),(980,395));flag(v,980,395)
 for x in [810,900]:wire(v,(x,335),(x-20,335),(x-20,395))
 for x in [850,940]:wire(g,(x,335),(x+15,335),(x+15,300))
 wire(g,(865,300),(955,300),(955,285));flag(g,955,285,'ground')
 wire(ss,(455,460),(425,460),(425,390),(405,390));label(g,(365,390),(345,390),'ground');wire(fb,(455,490),(400,490),(400,520),(335,520),(335,565),(310,565));wire(fb,(310,475),(335,475),(335,520));wire(fb,(210,565),(230,565),(230,610),(335,610),(335,565));wire(v,(170,565),(145,565),(145,535),(250,535),(250,565),(270,565));wire(v,(145,535),(120,535));flag(v,120,535);label(g,(270,475),(245,475),'ground');return w,flags

def expected(i):
 n=N[i]; v='+7V4_'+n;vin='VIN_'+n;fb='FB_'+n;sw='SW_'+n;b='BST_'+n;m='MODE_'+n;ss='SS_'+n;g='GND';r=8+i*3;c=10+i*10
 return {f'U{4+i}':['',fb,g,'',ss,sw,b,vin,g,m],f'F{1+i}':['VBAT_3S',vin],f'L{1+i}':[sw,v], f'R{r}':[m,g],f'R{r+1}':[v,fb],f'R{r+2}':[g,fb],**{f'C{c+j}':z for j,z in enumerate([[b,sw],[vin,g],[vin,g],[vin,g],[v,g],[v,g],[v,fb],[g,ss]])}}
def wirepage(i):
 w,flags=plan(i); n=N[i]; p=pages[i]; log=D/('wired-'+n+'.json'); done=read(log.name) if log.exists() else [];ops=[['sch','wire','--net',net,'--points',json.dumps(coords,separators=(',',':'))] for net,coords in w];ops += [['sch','netflag','--net',net,'--kind',kind,'--x',x,'--y',y] for net,x,y,kind in flags];ops += [['sch','no-connect','--designator',f'U{4+i}','--pin','1,4']];
 for j,op in enumerate(ops):
  if j in done:continue
  run(*op,p=p);done.append(j);store(log.name,done)
 run('sch','save',p=p); check(i)
def check(i):
 pp=pages[i]; data=capture(pp);store('readback-'+N[i]+'.json',data); exp=expected(i);bad=[]
 for comp in data:
  ref=comp.get('designator');
  if ref not in exp:continue
  for pin in comp['pins']:
   a=pin['net'];b=exp[ref][int(pin['pinNumber'])-1];
   if a!=b:bad.append((ref,pin['pinNumber'],a,b))
 store('audit-'+N[i]+'.json',bad);print(N[i],bad,flush=True)
if __name__=='__main__':
 for i in map(int,sys.argv[1:]):wirepage(i)

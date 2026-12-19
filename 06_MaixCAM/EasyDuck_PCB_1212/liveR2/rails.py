from build import *
j=int(sys.argv[1]);u=[left,right,head][j];prefix=['left','right','head'][j];tag=prefix.upper();ref='U'+str(4+j);term='J'+str(15+j);r=21+j*2;en='EN_'+tag
p=pinrows(prefix+'pre');q=p[ref];assert q['x']==500 and q['y']==480
pin={v['pinNumber']:v for v in q['pins']};assert pin['1']['x']==455 and pin['1']['y']==500 and pin['1']['noConnected']
if len(sys.argv)==2:
 ids=[p[term]['primitiveId']]+[k for k,m in docs[u]['COMPONENT'].items() if (m['x'],-m['y']) in [(995,405),(985,405),(1020,395)]]+[k for k,v in wires(u).items()if any(a[2]==1040 and a[3]in (395,405) for a in v)];assert len(ids)==5 and p[term]['pins'][0]['net']=='+7V4_'+tag
 steps=[delete(ids),place('ten','R'+str(r),390,675),place('ten','R'+str(r+1),510,675),wire('VCC5V0_SYS',370,675,315,675),wire('GND',530,675,555,675,555,650),wire(en,410,675,490,675),nc(ref,1,False),wire(en,455,500,435,500,435,675)]
 export(prefix+'go',u,steps)
else:
 z=load(prefix+'end');nets={pin:n['net'] for n in z['nets'] for pin in n['pins']};print(prefix,nets.get(ref+'.1'),[n for n in z['nets']if n['net']==en],z['floatingPins'],[(v['type'],v['level']) for v in z['check']['findings']][:6]);assert nets[ref+'.1']==en and nets[f'R{r}.2']==en and nets[f'R{r+1}.1']==en and nets[f'R{r}.1']=='VCC5V0_SYS' and nets[f'R{r+1}.2']=='GND';assert term+'.1' not in nets
 for k,m in p.items():
  if k==term:continue
  for a in m['pins']:
   if a['net']:assert nets[k+'.'+a['pinNumber']]==a['net'],(k,a)

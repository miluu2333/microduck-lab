from pathlib import Path
import json,subprocess,sys
D=Path(__file__).resolve().parent
E=Path.home()/'.local/bin/easyeda.exe'; W='1b75b392-6326-4913-94a0-90782d91331b'
def store(n,v): (D/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def read(n): return json.loads((D/n).read_text(encoding='utf-8-sig'))
def run(*cmd,p=None,raw=False):
 a=[str(E),*map(str,cmd),'--window',W]; a+=['--doc',p] if p else []; s=subprocess.run(a,capture_output=True,encoding='utf8',errors='replace'); out=s.stdout
 if s.returncode: raise RuntimeError(str(a[1:8])+' '+(s.stderr+' '+out)[-2400:])
 if raw:return out
 o=json.loads(out); assert o.get('ok',True),o; return o.get('result',o)
N=['LEFT','RIGHT','HEAD']; titles=['左腿','右腿','头颈']; pages=['16beb76fd48a74ce']
if (D/'pages.json').exists():pages=read('pages.json')
def spec(i):
 c=10+10*i;r=8+3*i
 return [(f'U{4+i}','C22392669',0,500,480,0),(f'F{i+1}','0451010.MRL',0,690,650,0),(f'L{i+1}','XAL1010-472',0,740,395,0),(f'R{r}','52.3k_0603',0,665,550,0),(f'R{r+1}','113k_0603',1,290,565,0),(f'R{r+2}','10k_0603',1,290,475,0),(f'C{c}','C14663',0,650,430,0),(f'C{c+1}','GRM32ER71E226KE15L',0,825,585,0),(f'C{c+2}','GRM32ER71E226KE15L',0,900,585,0),(f'C{c+3}','C14663',0,975,585,0),(f'C{c+4}','GRM32ER71E226KE15L',0,830,335,0),(f'C{c+5}','GRM32ER71E226KE15L',0,920,335,0),(f'C{c+6}','100pF_0603_C0G',0,190,565,0),(f'C{c+7}','C14663',0,385,390,0)]
def capture(p):return run('sch','list','--include-pins','--include-bbox',p=p)['components']
def place(i):
 while len(pages)<=i:
  pages.append(run('sch','page-new','--schematic','e5cbce4be36ece02')['pageUuid']);store('pages.json',pages)
 p=pages[i]
 if i:run('sch','page-rename','--page',p,'--name','7V4 '+titles[i]+' · TPS56A37')
 seen={a.get('designator') for a in capture(p)}
 for ref,key,idx,x,y,rot in spec(i):
  if ref in seen:continue
  cp=read('query-'+key+'.json')[idx];run('sch','place','--lib',cp['libraryUuid'],'--uuid',cp['uuid'],'--x',x,'--y',y,'--rotation',rot,'--designator',ref,p=p)
 run('sch','save',p=p);store('geometry-'+N[i]+'.json',capture(p)); print('placed',N[i],flush=True)
if __name__=='__main__':
 for i in map(int,sys.argv[1:]):place(i)




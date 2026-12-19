from map3 import *
import math,shapely as sh
T=get('R3_review/current.epro2');D=json.load(open('R3_review/current.json',encoding='utf-8-sig'));A={x['designator']:x for x in D['components']};mm=.0254;ta='5b0bd55da425997cee091023974c7bb4';dest=Path('R3_review')
def poly(x):
 z=[m*mm for m in x if type(m)!=str];return sh.Polygon(list(zip(z[::2],z[1::2])))
def pad(r):
 k,num=r.split('.');p=next(m for m in A[k]['pads']if m['padNumber']==num);return p['x']*mm,p['y']*mm
def center(r):return A[r]['x']*mm,A[r]['y']*mm
def box(c):return sh.box(*[c['bbox'][k]*mm for k in ('minX','minY','maxX','maxY')])
def rounded(v):return tuple(round(n,3)for n in v)
board=poly(next(m['path']for m in T[pcb]['POLY'].values()if m['layerId']==11));reg=poly(next(iter(T[pcb]['REGION'].values()))['path'][0]);holes=[poly(m['path'][0])for m in T[pcb]['FILL'].values()];
if __name__=='__main__':
 print('board',board.bounds,reg.bounds,reg.centroid,[(rounded(h.centroid.coords[0]),rounded(h.bounds))for h in holes]);print('DRC',json.load(open('R3/drcfinal.json'))['counts']);print('equality',D['semanticSha256']==json.load(open('R3/review2.json'))['semanticSha256']);
 for r in 'J6 U7 SW1 U9 U2 U3 F1 F2 F3 F4 U4 U5 U6 U10 R5 R20 L1 L2 L3 L4 C2 RP1 RP2 RP3 CN16 CN15'.split():
  p=A[r];q=box(p);print(r,rounded(center(r)),p['layer'],p['rotation'],rounded(q.bounds),rounded([q.bounds[2]-q.bounds[0],q.bounds[3]-q.bounds[1]]))
 for i,j in [('J6.2','F1.1'),('J6.2','F2.1'),('J6.2','F3.1'),('J6.2','F4.1'),('F4.2','U10.5'),('R5.2','U7.1'),('U7.2','U10.4'),('R20.2','U10.4'),('L4.2','CN16.1'),('L4.2','SW1.2'),('SW1.1','CN15.1'),('U10.5','C9.2'),('U10.3','R6.1'),('U10.3','R19.2'),('U4.8','C13.1'),('U5.8','C23.1'),('U6.8','C33.1'),('U4.6','L1.1'),('U5.6','L2.1'),('U6.6','L3.1'),('L1.2','U9.2'),('L2.2','U2.2'),('L3.2','U3.2'),('U4.2','R9.2'),('U5.2','R12.2'),('U6.2','R15.2'),('RP1.1','R10.1'),('RP2.1','R13.1'),('RP3.1','R16.1')]:print(i,j,round(math.dist(pad(i),pad(j)),2))
 for r in ['L1','L4','U9','F1','J6','C14','R6','C19','U7','C2','RP1','CN16']:print(r,props[r].get('Description'),props[r].get('Supplier Part'))
 tt=T[ta];a=at(tt);print('ta',[(a[i]['Designator'],rounded((v['x']*mm,v['y']*mm)),v['angle'],v['layerId'])for i,v in tt['COMPONENT'].items()if '292253' in T[a[i]['Footprint']]['META']['META']['title']]);print('outline',[v['path'][:42]for v in tt['POLY'].values()if v['layerId']==11][-1]);print([(v['layerId'],v['path'][:7])for v in T[pcb]['POLY'].values()]);print('reg',T[pcb]['REGION'])

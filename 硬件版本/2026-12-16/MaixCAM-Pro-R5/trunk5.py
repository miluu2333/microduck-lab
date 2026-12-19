from audit5 import *
import re
def check():
 b=normalize(tag);full=b.obs[:]
 copper=b.cu
 p=read(tag+'-check.json')
 warnings=[z for z in p['findings']if z['type']=='parallel-coupling']
 drec=[]
 lines={z['primitiveId']:z for z in copper['lines']}
 for z in warnings:
  f=re.search(r'parallel traces ([.0-9]+) mil apart over ([.0-9]+) mil',z['message'])
  assert f
  aa,bb=[lines[k]for k in z['primitives']];drec.append([z['layer'],aa['net'],bb['net'],round(float(f[1])*u,4),round(float(f[2])*u,4),round(aa['lineWidth']*u,4),round(bb['lineWidth']*u,4),*z['primitives']])
 writecsv('平行线提示.csv',['板层 ID','网络 A','网络 B','工具标注间距 mm','平行段近似长度 mm','线宽 A mm','线宽 B mm','线段 A','线段 B'],drec)
 circuits=[]
 for n,thresh,core,optional in [(g,.5,nets[g],[]),(R,.4,['R27.2','R28.2','U9.2','U2.2','U3.2','C2.1'],['U4.18','U5.18']),(s5,.4,['L4.2','C19.2','C6.2','SW1.2','CN16.1'],['R6.2','C5.2','R21.2','R23.2'])]:
  def useful(o):return o['ty']!='td' and o['n']==n and (o['ty']!='line' or o['d'][2]+.00001>=thresh)
  sub=[o for o in full if useful(o)]
  graph=nx.Graph();graph.add_nodes_from(z['key']for z in sub)
  tree=sh.STRtree([o['geom']for o in sub])
  for o in sub:
   for i in tree.query(o['geom'],predicate='intersects'):
    k=sub[i]
    if k['l']==12 or o['l']==12 or k['l']==o['l']:graph.add_edge(o['key'],k['key'])
  comp=nx.node_connected_component(graph,core[0]);actual={k for k in comp if k in pads}
  assert actual==set(core)and set(nets[n])-actual==set(optional)
  circuits.append(dict(net=n,threshold_mm=thresh,pads_remaining_on_backbone=sorted(actual),branches_excluded=sorted(optional),excluded_track_segments=sum(o['ty']=='line'and o['n']==n and not useful(o)for o in full)))
 save(ev/'主干连通性复算.json',circuits)
 viaa=read(tag+'-via-audit.json')
 assert len(viaa)==198
 allpads=sorted({k for k in names if own[k]in ('J1','J2','J7','U2','U3','U9')},key=lambda a:(own[a],int(pads[a]['padNumber'])))
 m=read(tag+'-after-drill.json');rmat={j['net']:j for j in m}
 writecsv('排针与舵机引脚.csv',['位号','引脚','网络','同网络逻辑引脚','连通组数','坐标 X mm','坐标 Y mm'],[[own[a],pads[a]['padNumber'],names[a]or 'NC',' '.join(rmat[names[a]]['pins'])if names[a]else '',rmat[names[a]]['regions']if names[a]else '',*[round(y,4)for y in centers[a]]]for a in allpads])
 print('widest',[(a['net'],len(a['pads_remaining_on_backbone']),a['branches_excluded'])for a in circuits])
 print('finding',Counter(z['type']for z in p['findings']))
 print('signal lengths',[(z['net'],z['pins'],z['length_mm'])for z in m if z['net'].startswith(('TOF_SPI','H3_A','TOF_A'))])
 print('ground',len(nets[g]),[a['net'] for a in read(tag+'.json')['copper']['pours']])
if __name__=='__main__':check()


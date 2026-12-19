from moduleplan import *
def metric(q,l):
 def pin(r,k):
  ar=[center(*p[2:6])for p in q[ref[l][r]]['pads']if int(p[0])in k]
  return sh.union_all(ar)
 def dis(r,k,t,h):return round(pin(r,k).distance(pin(t,h)),3)
 return [min(dis('ic',[12,13,14,23],'L',[1]),100),dis('L',[2],'sh',[1]),dis('L',[2],'out',[1]),min(dis('ic',[6,7,8,22],r,[1])for r in ['in1','in2']),dis('ic',[16],'rd',[2]),dis('sh',[2],'ic',[18])]
def main():
 metrics={l:[metric(q,l) for q in [old,d]]for l in 'AB'}
 print(metrics)
 for q in (old,d):
  for k in targets:
   assert len(q[k]['pads'])==len(old[k]['pads'])
   assert q[k]['layer']==old[k]['layer']
   for p in q[k]['pads']:assert p[1]==pd(net)[k][p[0]]
 errs,gaps=check(d,False);assert not errs
 print('min envelopes',gaps[:3])
 doc=dict(current=old,plan=d,ref=ref,outline=pts,holes=holes,metrics=metrics,date=snap['capturedAt'],ver=snap['semanticSha256'][:12])
 page=Path('power9.html').read_text('utf-8-sig').replace('/*DATA*/',json.dumps(doc,ensure_ascii=False,separators=(',',':')))
 (out/'EasyDuck-Power.html').write_text(page,'utf-8')
 with (out/'模块建议坐标.csv').open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.writer(f);w.writerow(['通道','面','位号','型号','规格','原X mm','原Y mm','建议X mm','建议Y mm','建议角度 °','相对芯片X mm','相对芯片Y mm','工程网络'])
  for l in 'BA':
   ic=d[ref[l]['ic']]
   for k in ref[l].values():
    t=d[k];w.writerow([l,'顶层'if l=='B'else '底层',k,t['mpn'],t['val'],old[k]['x'],old[k]['y'],t['x'],t['y'],t['rot'],round(t['x']-ic['x'],4),round(t['y']-ic['y'],4),' / '.join(sorted(set(p[1]for p in t['pads']if p[1])))])
if __name__=='__main__':main()

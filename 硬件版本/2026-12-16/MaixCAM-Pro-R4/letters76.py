from refine76 import *
def better():
 ss=read('leg1.json')
 ss.update(R9=[23.85,34.375],R21=[25.12,34.375])
 for k,(l,s,x,y,f)in read('legends.json')['free'].items():
  if s=='EasyDuck R4':ss[k]=[28.68,43.81]
 vv=parse('horizontal')
 for k,m in vv.items():
  if m.label=='A ADJ':ss[k]=[21.79,15.26]
 ss.update(C1=[19.647,11.61],R17=[19.647,14.47],R7=[19.647,15.56])
 return ss
def act():
 src='horizontal';t=parts(src+'-parts.json');finalid(src);assert not channel_delta(src)
 arr=refine(src);ss=better()
 assert not la.faults() and set(ss)==set(arr)
 assert not audit(arr,ss,verbose=True)
 longshow(arr,ss)
 act1=[];act2=[]
 for r in sorted(t):
  x,y,d,l=loc[r];c=t[r];old=la.orig[r]
  if all(abs(n-z)<.000005 for n,z in zip((x,y,d,l),old)):continue
  assert r not in fixed and l==old[-1] and not c['locked']
  kw=fmt(x,y)
  if old[2]!=d:kw['rotation']=d
  act1.append(mod(c,'m'+r,**kw))
 assert len(act1)==9,list(s['id']for s in act1)
 for k,m in arr.items():
  x,y=ss[k]
  if math.hypot(x-m.ref()[0],y-m.ref()[1])>.001 or (m.own and 'm'+m.own in [v['id']for v in act1]):
   payload=m.step(x,y)
   if k=='C4':payload['payload']['rotation']=0
   act2.append(payload)
 print('refinements',len(act1),len(act2))
 save('silk-desired.json',ss)
 save('desired76.json',{r:pt for r,pt in loc.items() if r not in fixed})
 book('detail76',act1+act2);usebase('detail76',src+'-parts.json')
def final_checks(tag,verbose=True):
 finalid_adapt(tag)
 arr=init(tag);assert not la.faults(),la.faults()
 ss=read('silk-desired.json')
 if set(ss)!=set(arr):raise ValueError('text identity')
 diff=[(k,arr[k].label,[float(x) for x in arr[k].ref()],v)for k,v in ss.items()if math.dist(v,arr[k].ref())>.0033]
 print('labels shifted:',len(diff),diff[:6])
 issues=audit(arr,verbose=verbose)
 print('nonhorizontal',[(q['Text'],q['Rotation'])for q in texts(tag) if ang(q['Rotation'])])
 return issues,diff
def finalid_adapt(tag):
 t=parts(tag+'-parts.json');base=parts('horizontal-parts.json');target=read('desired76.json')
 assert not channel_delta(tag);locallink(tag)
 assert set(t)==set(n76)==set(base);fixed_ok(t)
 for r,c in t.items():
  src=base[r]
  assert uid(c)==keepid(r) and only_nets(c,n76[r]) and all(src.get(k)==c.get(k)for k in ('name','supplierId','manufacturerId','locked','addIntoBom','primitiveId')),r
  pt=target[r] if r in target else orig[r];assert all(abs(v-k)<.00004 for v,k in zip((c['x']*u,c['y']*u,ang(c['rotation']),c['layer']),pt)),r
 assert no_copper_change(read(tag+'.json'))
 la.startup('horizontal-parts.json',target)
 tmp=deepcopy(pads);la.startup(tag+'-parts.json')
 assert all(all(x.hausdorff_distance(y)<.004 for x,y in zip(ps,tmp[r])) and len(ps)==len(tmp[r]) for r,ps in pads.items())
 print('verified project library, associations, nets, frozen sites, board, copper, 76 placements, 245 measured contact envelopes')
if __name__=='__main__':
 if len(sys.argv)==1:act()
 else:final_checks(sys.argv[1])


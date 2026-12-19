from letters76 import *
def makeit(tag='draftqa'):
 arr=init(tag)
 height=read(r2/'fit'/'parts.json')['parts']
 b={}
 for r,g in gg.items():
  col=height[added.get(r,r)]
  assert col['model']==a[r]['manufacturerId'],(r,col['model'],a[r]['manufacturerId'])
  rad=5 if r in ('C14','C24')else 3.15 if r in ('C2','C17','C27',*added)else 0
  b[r]=dict(layer=loc[r][3],height=col['h'],bbox=list(g.bounds),radius=rad,model=col['model'])
 name=tag+'-parts.json'
 save('fit76-input.json',dict(source=name,sha=hashlib.sha256(Path(name).read_bytes()).hexdigest(),objects=b))
 print('items',len(b),collections.Counter(d['layer'] for d in b.values()))
 print('corner gap 5mm posts',[(i+1,min((round(g.distance(P(*h.centroid.coords[0]))-2.5,3),r)for r,g in gg.items()))for i,h in enumerate(holes)])
if __name__=='__main__':makeit()

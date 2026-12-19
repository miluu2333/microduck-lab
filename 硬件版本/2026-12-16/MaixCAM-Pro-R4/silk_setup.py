from channels import *
def texts(snap):
 return [v for v in read(snap+'.json')['silk'] if v['Kind']=='string' or v['Key']=='Designator']
def info(t):
 # side, content, desired center (mm), measured later, height
 v=[(1,'MaixCAM Pro',28.68,41.45,38),(1,'H2  UART1',12.25,.89,33),(1,'H3  SPI4',47.76,.89,33),(1,'ToF',52.98,24.52,36),(1,'3S+',58.55,35.74,40),(1,'GND',58.55,28.54,38),(1,'A ADJ',21.16,15.20,34),(1,'B ADJ',47.9,13.41,34)]
 for r,h in zip(('U9','U2','U3'),('LEFT','RIGHT','HEAD')):
  ys={int(w['padNumber']):w['y']*u for w in t[r]['pads']}
  assert pins(t[r])=={'1':'DATA','2':net,'3':'GND'}
  v.append((1,h,1.78,ys[2],34))
  for i,z in [(1,'DATA'),(2,'7.4V'),(3,'GND')]:
   v.append((1,z,4.78,ys[i],34))
 return v
kept={'EasyDuck R3':('EasyDuck R4',28.68,43.81,52),'FAN 15x15':('FAN 15x15',31.35,5.27,32),'LEFT':('LEFT',4.56,17.78,38),'RIGHT':('RIGHT',4.56,28.185,38),'HEAD':('HEAD',4.56,38.44,38),'SERVO 7.4V':('SERVO 7.4V',6.42,40.22,34)}
def fmt(x,y):
 return dict(x=round(x/u,4),y=round(y/u,4))
def prep():
 src='linked';finalid(src);assert not channel_delta(src)
 t=parts(src+'-parts.json')
 s=texts(src);assert len(s)==82 and all(w['BBox']for w in s)
 assert {v['Text']for v in s if v['Key']=='Designator'}==set(t)
 groups=collections.defaultdict(list);step=[]
 def add(label,op,**d):
  step.append(dict(id=label,action='pcb.silk.'+op,payload=d))
 free={}
 for w in s:
  r=w['Text'];l=w['Layer']-2
  if w['Kind']=='string':
   content,x,y,f=kept[r]
   free[w['ID']]=[l,content,x,y,f]
   width=(w['BBox']['MaxX']-w['BBox']['MinX'])*u*f/w['FontSize']
   adjust=fmt(x+(.5 if l==2 else -.5)*width,y+.5*u*f)
   if r!=content:adjust['text']=content
   add('text'+str(len(free)),'set',primitiveIds=[w['ID']],fontSize=f,lineWidth=7 if f>40 else 6,**adjust)
  else:
   assert t[r]['primitiveId']==w['CompID'] and l==t[r]['layer']
   fs=34 if r[0] in 'UJL' or r.startswith(('RP','CN','SW')) else 32 if r.startswith('F')or r in ('C2','C14','C24','R27','R28','C40','C41','C42','C43','C27','C17')else 29
   groups[fs].append(w['ID'])
 for f,ids in sorted(groups.items()):
  add('upright'+str(f),'set',primitiveIds=ids,rotation=0,fontSize=f,lineWidth=6 if f>30 else 5)
 req=info(t)
 for i,(l,z,x,y,f)in enumerate(req):
  add('legend'+str(i+1),'add',text=z,layer=2+l,fontSize=f,lineWidth=6,rotation=0,**fmt(x-.275*len(z)*f*u,y+.5*f*u))
 book('legend76',step);usebase('legend76',src+'-parts.json')
 save('legends.json',dict(free=free,new=req))
def verify(tag):
 t=parts(tag+'-parts.json');s=texts(tag)
 assert len(t)==76 and set(t)==set(n76)
 print('count',len(s),'missing bboxes',sum(w['BBox']is None for w in s),'classes',collections.Counter((w['Kind'],w['FontSize'],ang(w['Rotation'])) for w in s))
 assert len(s)==102 and all(w['BBox']for w in s)
 print('layers',[(w['Text'],w['Layer'],w['CompLayer'])for w in s if w['Key']=='Designator'and w['Layer']!=w['CompLayer']+2])
 print('old',[(x['Text'],x['Layer'],np.round([b*u for b in x['BBox'].values()],2).tolist())for x in s if x['Kind']=='string'][:10])
if __name__=='__main__':prep()

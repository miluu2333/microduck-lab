"""只读复算 EPRU 直焊位相邻铜边、钢网层和电源反灌路径。Python 3.10+。"""
import sys,math,json
from verify_portable import HERE,read_export,unpack,release,rows_by_kind,load
if not __debug__:raise SystemExit('请勿使用 -O')
def compute():
 e=read_export(release)
 _,d=unpack(e)
 c={x['designator']:x for x in load('placed.json')['components']}
 assert set(c)==set(d)
 def lib(name):return rows_by_kind(e['docs'][d[name]['footprint']])
 lands='J3 J4 J5'.split(); others='R27 R28 R29'.split()
 assert set(k for k in d if d[k]['footprint']==d['J3']['footprint'])==set(lands+others)
 for k in lands+others:
  assert len(c[k]['pads'])==2 and all(p['topPasteExpansion']==0 for p in lib(k)['PAD'].values())
  if k in lands:assert c[k]['layer']==1
 windows={}
 for u in ('U4','U5','U6'):
  libu=lib(u)
  for p in libu['PAD'].values():
   if p['num']not in ('21','22','23'):continue
   keys=[k for k,v in libu['FILL'].items()if v['layerId']==7 and v['path']==[p['defaultPad']['path']]]
   assert len(keys)==1
   a=[x for x in p['defaultPad']['path']if type(x)!=str]
   w,h=[round((max(seq)-min(seq))*.0254,6)for seq in (a[::2],a[1::2])]
   windows[u+'.'+p['num']]=dict(fill=keys[0],local_bounds_mm=[w,h],mount_layer=c[u]['layer'])
 assert len(windows)==9
 P={k+'.'+p['padNumber']:p for k,q in c.items()for p in q['pads']}
 expected={'R7.2':'DATA','R17.1':'SERVO_IO','R17.2':'MAIX_3V3','R7.1':'SERVO_IO','CN16.1':'VCC5V0_SYS','J7.1':'MAIX_3V3','J7.2':'MAIX_3V3'}
 for i,side in enumerate(('LEFT','RIGHT','HEAD')):
  j='J'+str(i+3)
  expected.update({j+'.1':'+7V4_'+side,j+'.2':'GND','R'+str(21+2*i)+'.2':'VCC5V0_SYS','R'+str(21+2*i)+'.1':'EN_'+side})
 assert all(P[k]['net']==net for k,net in expected.items())
 close=[]
 for i in lands:
  for a in c[i]['pads']:
   pin=i+'.'+a['padNumber']
   assert a['layer']==1 and a['shape'][0]=='RECT'and a['shape'][-1]==0
   for u,body in c.items():
    for b in body['pads']:
     k=u+'.'+b['padNumber']
     if b['layer'] not in (1,12) or k==pin or (u==i and k<pin):continue
     dx=abs(a['x']-b['x'])-a['width']/2
     dy=abs(a['y']-b['y'])-a['height']/2
     if b['shape'][0]=='POLYGON':
      xy=[v for v in b['shape'][1]if not isinstance(v,str)]
      sx,sy=xy[::2],xy[1::2]
      X=max(0,min(sx)-a['x']-a['width']/2,a['x']-a['width']/2-max(sx))
      Y=max(0,min(sy)-a['y']-a['height']/2,a['y']-a['height']/2-max(sy))
      assert math.hypot(X,Y)*.0254>1.5,(pin,k)
      continue
     bx=dx-b['width']/2;by=dy-b['height']/2
     if math.hypot(max(0,bx),max(0,by))*.0254>1.5:continue
     if b['shape'][0]=='RECT':
      assert b['shape'][-1]==0 or dx<=0 or dy<=0
      gap=math.hypot(max(0,bx),max(0,by))
     elif b['shape'][0]=='ELLIPSE':
      assert abs(b['width']-b['height'])<1e-6
      gap=math.hypot(max(0,dx),max(0,dy))-b['width']/2
     else:raise ValueError((k,b['shape']))
     if gap*.0254>1.5:continue
     close.append(dict(a=pin,b=k,net_a=a['net'],net_b=b['net']or'NC',gap_mm=round(gap*.0254,6),same_net=bool(a['net']==b['net'])))
 close.sort(key=lambda z:(z['gap_mm'],z['a'],z['b']))
 assert len(close)==15,len(close)
 check={(i['a'],i['b']):i['gap_mm']for i in close}
 for a,b in [('J3','U9'),('J5','U3')]:
  assert check[a+'.1',b+'.3']==check[a+'.2',b+'.1']==.82423
 assert check['J4.1','J6.2']==1.01981
 return dict(sha256=e['sha256'],scope='top copper projection, 1.500 mm, no solder or mask allowance',neighbors=close,
     DNP_paste_only=[k+'.'+p for k in lands for p in ('1','2')],preserve_paste=others,
     hot_pads=windows,signal_nets=expected)
if __name__=='__main__':
 x=compute();out=HERE/'直焊与钢网.json'
 if '--emit'in sys.argv and __import__('pathlib').Path(__file__).parent.name=='build':
  out.write_text(json.dumps(x,ensure_ascii=False,indent=2),'utf8')
 assert load(out.name)==x
 print('PASS',len(x['neighbors']),'pad pairs, 6 hand pads, 3 shunts and 9 power paste fills. No EDA or stencil changes.')


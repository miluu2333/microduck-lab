import json,pathlib
def read(s):return json.loads(pathlib.Path(s).read_text(encoding='utf-8-sig'))
def save(s,x):pathlib.Path(s).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
ref='../MaixCAM-Pro-R2/build/'
plan=read(ref+'bus-connect.json')
plan['meta']['name']='R3 servo direct single loads'
steps=plan['steps']=[]
def add(name,**payload):steps.append(dict(id='s%d'%(1+len(steps)),action='schematic.'+name,payload=payload))
components={c.get('designator'):c for c in read('bus.json')['result']['components']}
branch={'U9':'J3','U2':'J4','U3':'J5'}
def nets(doc,pcb=False):
 return {(c['designator'],p['padNumber' if pcb else 'pinNumber']):p['net'] for c in doc['components'] if c.get('designator') for p in c['pads' if pcb else 'pins']}
s=nets(read('bus.json')['result']);p=nets(read('pre.json'),True)
assert all(p[k]==v for k,v in s.items())
for r,(x,y) in zip(branch,[(760,330),(760,425),(925,320)]):
 pin=next(q for q in components[r]['pins'] if q['pinNumber']=='2')
 net=s[branch[r],'1']
 assert pin['noConnected'] and not s[r,'2'] and net.startswith('+7V4')
 add('pin.set_no_connect',designator=r,pins=['2'],noConnected=False)
 add('wire.create',points=[[pin['x'],pin['y']],[x,pin['y']],[x,y]])
 add('netflag.create',kind='power',net=net,x=x,y=y,rotation=0)
save('r3.json',plan)
frame=read(ref+'frame-bus.json')
frame['frames']=[f for f in frame['frames'] if f['id']=='ezd-ttl']
frame['frames'][0].update(title='单舵机直插   1 DATA   2 +7.4V   3 GND   禁串供',fontSize=12)
save('frame.json',frame)



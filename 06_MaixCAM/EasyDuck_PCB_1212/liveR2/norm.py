from fans3 import *
f=json.load(open('R3/withfan.json'));labels=[m for m in f['silk']if m['Key']=='Designator'];assert len(labels)==89 and {m['Text'] for m in labels}==set(a)
steps=[('pcb.silk.set',dict(primitiveIds=[m['ID'] for m in labels],fontSize=28,lineWidth=5,rotation=0))]
for m in f['silk']:
 if m['Kind']!='string':continue
 text,x,y={'FAN 25x25':('FAN 15x15',26.5,23.7),'FAN 5V':('EasyDuck R3',27.5,30.5),'S1':('LEFT',6.6,24.8),'S2':('RIGHT',60.9,23.5),'S3':('HEAD',21.4,36.8),'SERVO +6V':('SERVO 7.4V',31.8,38.2)}[m['Text']];steps.append(('pcb.silk.set',dict(primitiveIds=[m['ID']],fontSize=30,lineWidth=5,rotation=0,text=text,x=round(x/u,4),y=round(y/u,4))))
book('silknorm',steps)

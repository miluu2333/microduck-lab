from wires import *
def load(name):return json.load(open(name+'.json',encoding='utf-8-sig'))['result']
def export(name,u,steps):
 assert u in pages
 data=dict(version=1,meta=dict(name=name,project='a4b16487bf9f45ee9432eb75375280d4',doc=u),steps=[dict(id='op'+str(j+1),action='schematic.'+k,payload=v) for j,(k,v) in enumerate(steps)])
 Path(name+'.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
def delete(ids):return ('primitives.delete',dict(primitiveIds=ids))
def wire(n,*pts):return ('wire.create',dict(points=list(zip(pts[::2],pts[1::2])),net=n))
def place(name,ref,x,y,rot=0):
 d=load(name)['components'][0];return ('component.place',dict(libraryUuid=d['libraryUuid'],uuid=d['uuid'],x=x,y=y,designator=ref,rotation=rot))
def nc(r,p,s):return ('pin.set_no_connect',dict(designator=r,pins=[str(p)],noConnected=s))
def mod(i,**kw):return ('component.modify',dict(primitiveId=i,patch=kw))
def pinrows(file):return {c['designator']:c for c in load(file)['components'] if c.get('designator')}
if __name__=='__main__':
 t=docs[aux];refs='Q9 R299 R300 Q10 R298 S4 S6 S1 S2 K1 K2 K3 K4 U8'.split();ids=[pinrows('prefan')[r]['primitiveId'] for r in refs];assert all(k in t['COMPONENT'] for k in ids)
 ids+=[k for k,m in t['COMPONENT'].items()if not at(t)[k].get('Designator') and m['x'] and (m['y']<=-570 or (m['x'],m['y']) in [(470,-470),(160,-355)])]
 ids+=[k for k,v in wires(aux).items()if (v[0][1]>420 and k!='0d6603aea4d6038e') or k=='116a29ec4ea09817'];ids+=[k for k,v in t['TEXT'].items()if v['value'] in ['风扇采购','散热风扇定位孔','开发板定位孔','5.2V_3A'] or 'tmall' in v['value']];print(len(ids),[at(t)[k].get('Name')for k in ids if k in t['COMPONENT']]);export('clean',aux,[delete(ids)])
 export('addpower',aux,[place('r47','R20',615,720),place('fuse','F4',485,720),nc('U7',3,False),nc('SW1',3,True),('component.replace',dict(primitiveId=pinrows('prefan')['R6']['primitiveId'],lcsc='C25767'))])

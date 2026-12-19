from mod import *
def sem(doc,name):
 s=run('sch','read',doc=doc);(D/name).write_text(s,encoding='utf8');return {c['designator']:{q['number']:q['net'] for q in c['pins']} for c in json.loads(s)['result']['components'] if c.get('designator')}
run('doc','reload',B);run('pcb','dump','--out',str(D/'pcb-verified.json'),'--include-copper',doc=B);b=load('pcb-verified.json'); print('PCB remaining',[(c['designator']) for c in b['components']],flush=True); assert not targets.intersection(c['designator'] for c in b['components']); x=sem(S,'servo-in.json');print(x,flush=True)
for pin,direction,dist in [('U2:3','right','30'),('C3:2','right','20')]:
 r,n=pin.split(':'); assert x[r][n]=='MAG_5V_IN';run('sch','disconnect','--pin',pin,doc=S);run('sch','connect','--pin',pin,'--direction',direction,'--offset',dist,'--kind','power','--net','+5V_SYS',doc=S)
run('sch','save',doc=S);run('doc','reload',S);print(sem(S,'servo-after.json'),flush=True)

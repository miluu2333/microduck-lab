"""Capability-based rescue demos. Dry-run only: cannot open a motor bus."""
import argparse,json,math,random,sys
from pathlib import Path
from dataclasses import dataclass
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'device'/'microduck_app'))
from track_vision import red_center

def observe(mode,v):
    if mode=='base': return {'intent':'hold' if not v['body_imu_valid'] else 'motion_request_only','motor_output':False}
    if mode=='listen':return {'loud_event':sum(x*x for x in v)/max(1,len(v))>.08,'bearing_deg':None}
    if mode=='sound' and v is None:return {'status':'not_connected','bearing_deg':None}
    if mode=='sound':return {'bearing_deg':v['deg'] if v['confidence']>=.75 and abs(v['deg'])<=180 else None}
    if mode=='rgb':return {'target_xy_normalized':red_center(bytes(v['rgb']),v['w'],v['h'])}
    if mode=='tof':
        # Synthetic three-sector depth grid in mm; indicates clearance, never certifies walkability.
        clear=[min(c) if c and all(x is not None and 50<x<=4000 for x in c) else None for c in v]; ok=[i for i,x in enumerate(clear) if x is not None and x>=600];return {'candidate_sector':('left','front','right')[max(ok,key=lambda i:clear[i])] if ok else None,'min_mm':clear,'walk_authorized':False}
    if mode=='thermal':return {'warm_cells':[[i,j] for i,row in enumerate(v) for j,t in enumerate(row) if 32<=t<=43],'person_confirmed':False}
    raise ValueError(mode)

def fixture(mode):
    if mode=='rgb':
        w,h=32,24;return {'w':w,'h':h,'rgb':list(b''.join(bytes((230,20,20) if 18<=x<28 and 6<=y<16 else (20,20,20)) for y in range(h) for x in range(w)))}
    return {'base':{'body_imu_valid':False},'listen':[.4,-.4]*32,'sound':None,'tof':[[300,350],[None,1500],[950,1010]],'thermal':[[21,22,23],[21,36,37]]}[mode]

@dataclass
class Node:
    name:str
    caps:set
    epoch:int=0
    mode:str='idle'
    until:float=0
    def assign(self,mode,now,ttl=2):
        if mode not in self.caps or ttl<=0:raise ValueError('unsupported role or lease')
        self.epoch+=1;self.mode=mode;self.until=now+ttl;return self.epoch
    def read(self,epoch,now,v):
        if now>=self.until:self.mode='idle'
        if epoch!=self.epoch or self.mode=='idle':return {'status':'hold'}
        return {'status':'report','node':self.name,'epoch':epoch,'mode':self.mode,'obs':observe(self.mode,v)}

def mission():
    a=Node('duck-A',{'listen'});b=Node('duck-B',{'rgb','tof'});events=[]
    def run(node,mode,t):
        e=node.assign(mode,t);r=node.read(e,t+.1,fixture(mode));events.append(r);return r
    if run(a,'listen',0)['obs']['loud_event']:
        if run(b,'tof',2)['obs']['candidate_sector']:run(b,'rgb',3)
    events.append(b.read(b.epoch,6,None));return events

def experiment():
    # Paired one-task-at-a-time trials: identical task, positions and capabilities.
    totals={k:[] for k in ('fixed_order','nearest_capable')}
    for seed in range(100):
        r=random.Random(seed); xs=[r.randrange(21) for _ in range(3)]; pos={k:xs.copy() for k in totals};caps=[{'rgb','tof'},{'rgb','sound'},{'tof','sound'}]; cost=dict.fromkeys(totals,0)
        for _ in range(30):
            mode=r.choice(['rgb','sound','tof']);x=r.randrange(21);eligible=[i for i in range(3) if mode in caps[i]]
            for k,ps in pos.items():
                i=eligible[0] if k=='fixed_order' else min(eligible,key=lambda j:abs(ps[j]-x));cost[k]+=abs(ps[i]-x);ps[i]=x
        for k in totals:totals[k].append(cost[k])
    return {k:sum(v)/len(v) for k,v in totals.items()}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices='base listen sound rgb tof thermal mission experiment'.split());p.add_argument('--input',type=Path,help='replace synthetic observation with JSON');a=p.parse_args();print(json.dumps(mission() if a.mode=='mission' else experiment() if a.mode=='experiment' else observe(a.mode,json.loads(a.input.read_text(encoding='utf8')) if a.input else fixture(a.mode)),indent=2))

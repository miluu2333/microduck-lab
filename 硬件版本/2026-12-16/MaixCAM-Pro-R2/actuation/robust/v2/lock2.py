"""Deployment-independent precommit, old failure regression and fresh validation."""
from holdout2 import HERE,conditions,V2,VALIDATION2
from trial2 import session,Option,digest,held_config
from validate_robust import verify
from argparse import ArgumentParser
import json

SEALED=HERE/'release.json'
FILES=('holdout2.py','feedback.py','options.py','trial2.py','lock2.py','verify2.py','test2.py')


def old_failures():
    output=[]
    files=list((HERE.parent/'validation').glob('*.json'))
    assert len(files)==40
    for f in sorted(files):
        d=json.loads(f.read_text(encoding='utf8'))
        if not d['passes_5ms']:output.append([d['form'],d['scenario'],d['latency']])
    assert len(output)==6
    return output


def signatures():
    return {name:digest(HERE/name) for name in FILES}


def regression_sources(lock):
    result={}
    for form,case,mode in lock['regression']:
        key=f"{form}_{lock[form]}_{case}_{mode}"
        source=HERE/'development'/(key+'.json')
        d=json.loads(source.read_text(encoding='utf8'))
        assert d['stage']=='development' and d['horizon']==0 and d['encoder']=='round'
        assert d['plan']==lock['plans'][form] and d['scenario']==case and d['latency']==mode
        result[key]=digest(source)
    return result


def freeze(walk,roll):
    from options import OPTIONS
    from dataclasses import asdict
    verify()
    assert signatures()['holdout2.py']==(HERE/'first_digest.txt').read_text().strip()
    assert all(not (HERE/key).exists() for key in ('validation','regression'))
    obj={'walk':walk,'roll':roll,'plans':{k:asdict(OPTIONS[v]) for k,v in [('walk',walk),('roll',roll)]},
         'v1':digest(HERE.parent/'frozen.json'),'files':signatures(),'regression':old_failures(),
         'validation':VALIDATION2}
    obj['regression_sources']=regression_sources(obj)
    with SEALED.open('x',encoding='utf8') as fp:json.dump(obj,fp,indent=2,ensure_ascii=False)
    print('Frozen v2',digest(SEALED))


def read_locked():
    verify()
    data=json.loads(SEALED.read_text(encoding='utf8'))
    assert data['files']==signatures() and digest(HERE.parent/'frozen.json')==data['v1']
    assert data['validation']==[list(v) for v in VALIDATION2] and data['regression']==old_failures()
    assert regression_sources(data)==data['regression_sources']
    return data


def evaluate(lane,count):
    assert 0<=lane<count<=2
    locked=read_locked()
    for stage in ('validation',):
        for form,case,mode in locked[stage][lane::count]:
            label=locked[form]
            cfg=conditions(case) if stage=='validation' else held_config(case)
            session(form,label,Option(**locked['plans'][form]),case,cfg,mode,stage)
            assert read_locked()==locked


def locked_host(form,zero,names):
    from feedback import host
    sealed=read_locked()
    return host(form,zero,names,Option(**sealed['plans'][form]))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--freeze',nargs=2,metavar=('WALK','ROLL'))
    p.add_argument('--lane',type=int,nargs=2,default=(0,1),metavar=('LANE','COUNT'))
    a=p.parse_args()
    if a.freeze:freeze(*a.freeze)
    else:evaluate(*a.lane)


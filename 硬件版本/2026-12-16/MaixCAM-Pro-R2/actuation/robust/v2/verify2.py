"""Offline numerical audit of both v2 sets by reusing the first-round verifier."""
from holdout2 import HERE,conditions
from lock2 import read_locked
from trial2 import held_config,np
from verify_traces import audit
import csv,json


def check_group(stage,lock):
    paths=sorted((HERE/stage).glob('*.json'))
    if stage=='regression':paths=[HERE/'development'/(key+'.json') for key in lock['regression_sources']]
    store=[]
    seen=set()
    for path in paths:
        d=json.loads(path.read_text(encoding='utf8'))
        form,case,mode=d['form'],d['scenario'],d['latency']
        assert d['stage']==('development' if stage=='regression' else stage) and d['encoder']=='round' and d['horizon']==0
        assert d['plan']==lock['plans'][form] and d['plan_id']==lock[form]
        cfg=conditions(case) if stage=='validation' else held_config(case)
        assert d['conditions']==json.loads(json.dumps(cfg))
        # For new names audit() performs an independent numeric check, without
        # applying the first trial's original held-out scenario dictionary.
        row=audit(path,{'plan':lock['plans']} if stage=='regression' else None)
        store.append(row)
        seen.add((form,case,mode))
    expected={tuple(v) for v in lock[stage]}
    assert seen==expected and len(store)==len(expected)
    output=HERE/(stage+'.csv')
    with output.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=store[0]);w.writeheader();w.writerows(store)
    print(stage,len(store),'traces independently checked.')
    summary=[]
    for form in ('walk','roll'):
        group=[r for r in store if r['form']==form]
        value=dict(stage=stage,form=form,n=len(group),passed=sum(x['passes_5ms'] for x in group))
        for k in ('max_mm','post5_mm','last2_mm','last4_mm','stop_mm','last4_speed_mm_s'):
            fields=[x[k] for x in group]
            value[k]=max(fields) if None not in fields else None
        summary.append(value)
        print(value)
    return summary


if __name__=='__main__':
    locked=read_locked()
    summary=check_group('regression',locked)+check_group('validation',locked)
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')


"""Recompute one or more saved runs serially. Existing results remain read-only."""
import argparse,json
from datetime import datetime
from validate_robust import HERE,verify,digest
from control import Plan,np
from rollout import run


def replay(keys):
    locked=verify()
    parent=HERE/'replay'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    parent.mkdir(parents=True,exist_ok=False)
    assert parent.resolve().is_relative_to(HERE.resolve())
    for key in keys:
        assert Path(key).name==key
        candidates=[f for group in ['validation','tune'] if (f:=HERE/group/(key+'.json')).is_file()]
        if len(candidates)!=1:raise ValueError('Use one exact key from validation.csv or tune.csv')
        src=candidates[0]
        original=json.loads(src.read_text(encoding='utf8'))
        assert original['trajectory_sha256']==digest(src.with_suffix('.npz'))
        if src.parent.name=='validation':
            assert original['plan']==locked['plan'][original['form']]
        result=run(original['form'],original['scenario'],original['latency'],original['plan_id'],
                   Plan(**original['plan']),original['conditions'],group=parent.relative_to(HERE))
        assert result['key']==key
        with np.load(src.with_suffix('.npz')) as a,np.load(parent/(key+'.npz')) as b:
            for field in ('trace','columns','send_apply_tick'):
                assert np.array_equal(a[field],b[field]),(key,field)
        for field in ('passes_5ms','reason','max_mm','stop_peak_mm','last4_speed_mm_s'):
            assert result[field]==original[field]
        print('Matched every trace and packet record:',key,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('keys',nargs='+')
    replay(p.parse_args().keys)

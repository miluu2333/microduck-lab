"""Reproduce complete sealed v2 cases without replacing any published records."""
import json,sys
from datetime import datetime
from lock2 import read_locked,Option,session,HERE
from trial2 import np,digest


def reproduce(keys):
    lock=read_locked()
    tag='rerun_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for key in keys:
        if key in lock['regression_sources']:stage='development'
        elif key in {f'{form}_{lock[form]}_{case}_{mode}' for form,case,mode in lock['validation']}:stage='validation'
        else:raise ValueError('Use one exact key from regression.csv or validation.csv')
        src=HERE/stage/(key+'.json')
        d=json.loads(src.read_text(encoding='utf8'))
        assert d['trajectory_sha256']==digest(src.with_suffix('.npz'))
        assert d['plan']==lock['plans'][d['form']]
        # trial2.session explicitly enforces the separation of validation and
        # development names. Only the destination directory changes here.
        from unittest.mock import patch
        dest=HERE/tag
        dest.mkdir(exist_ok=True)
        with patch('trial2.HERE',dest):
            got=session(d['form'],d['plan_id'],Option(**d['plan']),d['scenario'],d['conditions'],
                        d['latency'],stage)
        for field in ['passes_5ms','reason','max_mm','post5_mm','stop_mm','last4_speed_mm_s']:
            assert d.get(field)==got.get(field)
        with np.load(src.with_suffix('.npz')) as a,np.load(dest/stage/(key+'.npz')) as b:
            for field in ('trace','columns','send_apply_tick'):assert np.array_equal(a[field],b[field])
        print('All 5 ms states and packet schedules matched',key)


if __name__=='__main__':
    reproduce(sys.argv[1:] or ['walk_w5_se_d10'])


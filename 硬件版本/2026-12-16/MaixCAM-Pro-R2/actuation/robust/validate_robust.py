"""Seal the chosen plans once. Missing results can resume without changing conditions."""
from dataclasses import asdict
import argparse,json
from control import Plan
from protocol import VALIDATION,held_config
from rollout import HERE,run,digest
from bench_act import ROOT,CAL,LINE
FROZEN=HERE/'frozen.json'
CTL=ROOT/'15_双形态具身控制'
INPUTS=[
    HERE/'protocol.py',HERE/'control.py',HERE/'delay.py',HERE/'rollout.py',HERE/'validate_robust.py',
    HERE/'verify_traces.py',HERE/'test_robust.py',HERE/'candidates.py',
    HERE.parent/'bench_act.py',
    LINE/'precision_stop.py',LINE/'precision_lap.py',LINE/'stop_test.py',
    CTL/'locomotion.py',CTL/'plant.py',CTL/'arena.py',CTL/'physics/ft_fit/geometry.json',
    CAL,ROOT/'12_复刻参考/microduck-replica/software/training/src/mjlab_microduck/robot/hd1910/1910_m6.json',
]


def checksum():
    return {str(f.relative_to(ROOT.parent).as_posix()):digest(f) for f in INPUTS}


def freeze(roll,walk):
    from candidates import PLANS
    if (HERE/'validation').exists():raise RuntimeError('Validation already started')
    assert digest(HERE/'protocol.py')==(HERE/'protocol.txt').read_text().split()[-1]
    packet=dict(plan={k:asdict(PLANS[v]) for k,v in [('roll',roll),('walk',walk)]},
                candidate={'roll':roll,'walk':walk},files=checksum(),schedule=VALIDATION)
    with FROZEN.open('x',encoding='utf8') as f:
        json.dump(packet,f,indent=2,ensure_ascii=False)
    print('Frozen',digest(FROZEN))


def verify():
    locked=json.loads(FROZEN.read_text(encoding='utf8'))
    assert locked['files']==checksum()
    assert locked['schedule']==[list(c) for c in VALIDATION]
    return locked


def frozen_controller(form,zero,names):
    """Build the sealed host only. The caller supplies a measurement Frame.
    At each 5 ms call .act(frame). A packet exists only when .packets changes.
    The bus and scorer are separate and not exposed to this host.
    """
    from control import controller
    locked=verify()
    return controller(form,zero,names,Plan(**locked['plan'][form]))


def validate(i,n):
    assert 1<=n<=2 and 0<=i<n
    locked=verify()
    for form,case,mode in VALIDATION[i::n]:
        plan=Plan(**locked['plan'][form])
        run(form,case,mode,locked['candidate'][form],plan,held_config(case),'validation',True)
        assert verify()==locked


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',nargs=2,metavar=('ROLL','WALK'))
    p.add_argument('--split',nargs=2,type=int,metavar=('LANE','TOTAL'),default=(0,1))
    args=p.parse_args()
    if args.freeze:freeze(*args.freeze)
    else:validate(*args.split)





"""Replay complete, recorded Pilot commands from normal STAND. No pose injection."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import time

import precision_env  # noqa: F401
from plant import make_plant
from fine_return import FineReturn, distance

HERE=Path(__file__).resolve().parent
MODES={
    'reference': {},
    'noise': dict(noise_mm=.35,bias_mm=(.25,-.25)),
    'bias': dict(noise_mm=.35,bias_mm=(8.,0.)),
    'later': {},
    'left': {},
    'right': {},
    'left_recovery': {},
    'b1': dict(noise_mm=.35,bias_mm=(1.,0.)),
    'b2': dict(noise_mm=.35,bias_mm=(2.,0.)),
    'b4': dict(noise_mm=.35,bias_mm=(4.,0.)),
    'n1': dict(noise_mm=1.),
    'n2': dict(noise_mm=2.),
}


def replay(engine,form):
    source=HERE/f'{engine}_{form}_input.json'
    rec=json.loads(source.read_text('utf8'))
    b=make_plant(engine,form)
    count=0
    for command in rec['commands']:
        if not command:
            b.hold()
        else:
            s=b.step(*command)
            count+=1
            if s['fallen'] or s['contact']:
                raise ValueError('Invalid original trajectory')
    for k in ('t','x','y','yaw'):
        if abs(b.state()[k]-rec['end'][k])>1.e-8:
            raise ValueError(f'Original trajectory mismatch at {k}. Check inputs and plant version.')
    return b, count, hashlib.sha256(source.read_bytes()).hexdigest()


def validate(engine,form,mode,*,background=True):
    key=f'{engine}_{form}'+('' if mode=='reference' else '_'+mode)
    if mode in ('left','right','left_recovery'):
        bot=make_plant(engine,form)
        commands=[[0.,0.,0.]]*20+[[0.,0.,.55 if mode.startswith('left') else -.55]]*100
        if form=='roll':
            commands += [[-.10,0.,0.]]*31
        commands += [[0.,0.,0.]]*40
        for command in commands:
            z=bot.step(*command)
            assert not z['fallen'] and not z['contact']
        count=len(commands)
        digest=hashlib.sha256(json.dumps(commands).encode()).hexdigest()
    else:
        bot,count,digest=replay(engine,form)
    if mode=='later':
        # Let the original stance evolve for another 0.74 s before capture.
        for _ in range(37):
            bot.step(0.,0.,0.)
    s0=bot.state()
    settings=MODES[mode]
    from realign import RecoveryReturn
    controller=RecoveryReturn if mode=='left_recovery' else FineReturn
    r=controller(bot,background=background,**settings)
    start=time.perf_counter()
    start_mm=1000*distance(s0,r.origin)
    rows=[[s0['t'],s0['x'],s0['y'],s0['yaw'],s0['vx'],start_mm,'incoming',s0['height'],False,0]]
    n=0
    try:
        while not r.done:
            size=len(r.trace)
            s=r.step()
            if r.planning:
                time.sleep(.004)
                continue
            if len(r.trace)>size:
                rows.append([*r.trace[-1],s['height'],s['fallen'],len(r.plans)])
            if len(r.plans)>n:
                n=len(r.plans)
                row=r.plans[-1]
                print(key,n,round(row['before_mm'],2),round(row['expected_mm'],2),row['pulse']['kind'] or 'policy',
                      row['n'],round(row['wall_s'],2),flush=True)
    finally:
        r.close()
        bot.close()
    win=rows[-201:]
    validation=r.after_mm is not None and len(win)==201
    if validation:
        assert abs(win[-1][0]-win[0][0]-4.) < 1.e-7
        assert abs(win[100][5]-r.stop_mm)<1.e-8
        assert abs(win[200][5]-r.after_mm)<1.e-8
    with (HERE/(key+'.csv')).open('w',encoding='utf8',newline='')as out:
        writer=csv.writer(out)
        writer.writerow(['time_s','x_m','y_m','yaw_rad','vx_m_s','err_mm','phase','base_height_m','fallen','round'])
        writer.writerows(rows)
    ok=validation and max(z[5] for z in win)<=5 and not any(z[8] for z in rows) and r.success
    drift=1000*math.hypot(win[-1][1]-win[100][1],win[-1][2]-win[100][2]) if validation else None
    stats=dict(key=key,success=ok,reason=r.reason,ticks=len(r.trace),input_ticks=count,input_sha256=digest,
               options=settings,background=background,wall_s=time.perf_counter()-start,
               initial_xy_yaw=[s0['x'],s0['y'],s0['yaw']],start_mm=start_mm,
               max_before_mm=max(z[5] for z in win[:101]) if validation else None,
               max_after_mm=max(z[5] for z in win[100:]) if validation else None,
               stop_mm=r.stop_mm,plus2_mm=r.after_mm,drift_mm=drift,
               end_mm=rows[-1][5],fallen=any(z[8] for z in rows),
               min_height_m=min(z[7] for z in rows),plans=r.plans)
    print(key,{k:v for k,v in stats.items()if k not in ('plans','input_sha256','initial_xy_yaw')},flush=True)
    (HERE/(key+'.json')).write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf8')
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cases',nargs='*',default=('ft_walk','ft_roll','physics_walk','physics_roll'))
    parser.add_argument('--modes',nargs='+',choices=MODES,default=['reference'])
    parser.add_argument('--sync',action='store_true')
    args=parser.parse_args()
    for case in args.cases:
        engine,form=case.split('_')
        for mode in args.modes:
            validate(engine,form,mode,background=not args.sync)

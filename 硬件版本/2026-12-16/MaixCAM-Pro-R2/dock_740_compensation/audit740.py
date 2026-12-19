"""Reproduce every physical action in the saved 7.40 V trial. Audit centreline and dock separately."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import compensate as bench
from setup740 import configure, memory
CPU=configure() if __name__=='__main__' else None
from mission740 import digest, save, require, write_csv
from fine_return import advance,Pulse
from truth import record_steps
import csv,json,math,argparse
import numpy as np
import arena

def read(file):
    with file.open(encoding='utf8',newline='') as stream:
        return list(csv.DictReader(stream))

def replay_to_handover(b,path,form,rows):
    controls=json.loads((path/(form+'_commands.json')).read_bytes())
    require(controls['vin_v']==b.vin==7.40 and controls['form']==form,'run metadata')
    n=0
    worst=0.
    for cmd in controls['commands']:
        if not cmd:
            b.hold()
            continue
        s=b.step(*cmd)
        n+=1
        r=rows[n]
        for field,key in [('t','time_s'),('x','x_m'),('y','y_m'),('yaw','yaw_rad'),('height','height_m'),('vx','forward_m_s')]:
            worst=max(worst,abs(float(r[key])-s[field]))
        require(int(s['fallen'])==int(r['fallen']) and int(s['contact'])==int(r['virtual_contact']),'alert mismatch')
    require(n==len(rows)-1 and worst<1e-8,'prefix mismatch')
    return worst

def verify(mode,form,label):
    source=bench.HERE/'runs'/mode/label
    log=json.loads((source/f'{form}.json').read_bytes())
    for field in ('input_sha256','compensation_input_sha256'):
        require(all(digest(Path(p))==h for p,h in log[field].items()),'source or command hash changed')
    b=bench.prepare(form,mode)
    try:
        model=bench.model_report(b)
        require(model==log['model'] and model['kp']==bench.MODES[mode],'actuator settings')
        rows=read(source/(form+'_mission.csv'))
        mission=[]
        tail=[]
        volt=[]
        raw_update=b.bam.update
        def monitor():
            # Read only the effective supply calculation used by BAM at the previous sample.
            bam=b.bam
            act=bam.model.actuator
            duty=getattr(act,'duty_cycle',None)
            current=0. if duty is None else max(float(np.sum(duty*b.d.qfrc_actuator[bam.dof_indexes]/bam.model.kt.value)),0.)
            effective=max(bam.vin_min,act.vin-current*bam.vin_drop_resistance)
            raw_update()
            peak=float(np.max(np.abs(act.duty_cycle)))
            diff=float(np.max(np.abs(bam.control-effective*act.duty_cycle)))
            volt.append(dict(time_s=float(b.d.time),effective_v=effective,current_proxy_a=current,
                             max_abs_duty=peak,control_voltage_residual_v=diff))
        b.bam.update=monitor
        with record_steps(b,mission):
            mismatch=replay_to_handover(b,source,form,rows)
        require(len(mission)==4*(len(rows)-1)+1,'incomplete history')
        end=next((index for index,r in enumerate(rows) if r['phase']=='pivot'),None)
        crossed=next((k for k in range(1,len(mission)) if mission[k-1]['x_m']<0<=mission[k]['x_m']
                      and abs(mission[k]['y_m'])<.25 and mission[k]['time_s']>5.),None)
        complete=end is not None and crossed is not None
        last=crossed if complete else next((i*4 for i,r in enumerate(rows) if r['phase'] not in ('STAND','lap')),len(mission)-1)
        line=mission[:last+1]
        for index,r in enumerate(mission):
            x,y=r['x_m'],r['y_m']
            error=1000*abs(math.hypot(max(abs(x)-arena.HALF,0.),y-arena.RADIUS)-arena.RADIUS)
            require(abs(error-1000*abs(arena.track_error(x,y)))<1e-8,'centreline mismatch')
            r.update(on_lap=int(index<=last),track_abs_mm=error)
        peak=max(line,key=lambda r:r['track_abs_mm'])
        lap=dict(completed=complete,through_s=line[-1]['time_s'],samples=len(line),
                 peak_mm=peak['track_abs_mm'],peak_s=peak['time_s'],peak_xy_m=[peak['x_m'],peak['y_m']],
                 over_5mm=sum(r['track_abs_mm']>5 for r in line),camera_mode_end_s=rows[end]['time_s'] if end else None,
                 mode_peak_mm=max(r['track_abs_mm'] for r in mission[:4*end+1]) if end else None)
        result=dict(mode=mode,form=form,trial=label,model=model,cpu=CPU,prefix_max_diff=mismatch,
                    original_pilot_lap=lap,permission=log['prefix']['prefix_valid'],
                    mission_alerts=sum(bool(r['fallen'] or r['virtual_contact'] or r['warning']) for r in mission))
        write_csv(source/(form+'_mission_5ms.csv'),mission)
        if log.get('controller'):
            truth=read(source/(form+'_physics.csv'))
            trace=read(source/(form+'_control.csv'))
            motor=[Pulse(**p['pulse']) for p in log['controller']['plans']]
            pulses=iter((p,i) for p in motor for i in range(p.n+p.rest))
            with record_steps(b,tail):
                for r in trace:
                    if r['phase']=='validate':
                        b.step(0.,0.,0.)
                    else:
                        p,i=next(pulses)
                        advance(b,p,i)
            require(next(pulses,None) is None and len(tail)==len(truth),'terminal command count or restarts')
            terminal_max=0.
            for i,(saved,observed) in enumerate(zip(truth,tail)):
                for k in observed:
                    terminal_max=max(terminal_max,abs(observed[k]-float(saved[k])))
                require(abs(observed['time_s']-tail[0]['time_s']-.005*i)<1e-8,'clock issue')
            require(terminal_max<1e-8,'terminal motion mismatch')
            result.update(terminal_max_diff=terminal_max,terminal_steps=len(tail))
            if log['assessment']['window_complete']:
                require(all(r['phase']=='validate' for r in trace[-200:]),'not final verification')
                ref=model['reference_xy_m']
                values=[1000*math.hypot(r['x_m']-ref[0],r['y_m']-ref[1]) for r in tail[-801:]]
                require(len(values)==801 and abs(max(values)-log['assessment']['max_mm'])<1e-8,'truth mismatch')
                result.update(peak_mm=max(values),stop_mm=values[400],plus2_mm=values[-1],
                       over_5mm=sum(v>5. for v in values),samples=len(values))
        result['supply']=dict(min_v=min(r['effective_v'] for r in volt),max_v=max(r['effective_v'] for r in volt),
                 peak_duty=max(r['max_abs_duty'] for r in volt),
                 voltage_consistency=max(r['control_voltage_residual_v'] for r in volt))
        require(result['supply']['voltage_consistency']<1e-8,'inconsistent BAM control')
        write_csv(source/(form+'_bus.csv'),volt)
        save(source/(form+'_verified.json'),result)
        print(form,result,flush=True)
    finally:
        b.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=bench.MODES)
    p.add_argument('form',choices=['walk','roll'])
    p.add_argument('--label',default='first')
    a=p.parse_args()
    require(memory()['available_mb']>=2410,'host load')
    verify(a.mode,a.form,a.label)


"""Recheck newly recorded 7.40 V commands and compare fresh STAND zero-input trials."""
import sys
sys.dont_write_bytecode=True
from setup740 import HERE,APP,LOCAL,ANCHOR,PREC,VIN,configure,memory
CPU=configure() if __name__=='__main__' else None
import argparse,csv,json,math,time,gc
from mission740 import new_plant,verify_plant,plant,OUT,save,digest,require,write_csv
from truth import record_steps

def stats(frames):
    def first(k):
        return next((r['time_s'] for r in frames if k(r)),None)
    return dict(samples=len(frames),start_s=frames[0]['time_s'],last_s=frames[-1]['time_s'],
                first_failure_s=first(lambda r:r['fallen']),first_low_height_s=first(lambda r:r['z_m']<.075),
                first_tilt_s=first(lambda r:r['up_z']<.5),min_height_m=min(r['z_m'] for r in frames),
                last_height_m=frames[-1]['z_m'],last_up_z=frames[-1]['up_z'],min_up_z=min(r['up_z'] for r in frames),
                peak_xy_mm=1000*max(math.hypot(r['x_m'],r['y_m']) for r in frames),
                end_xy_mm=1000*math.hypot(frames[-1]['x_m'],frames[-1]['y_m']),
                peak_xy_speed_mm_s=max(r['speed_mm_s'] for r in frames),max_step_mm_s=abs(frames[-1]['forward_mm_s']),
                warnings=sum(r['warning'] for r in frames),contacts=sum(r['virtual_contact'] for r in frames))

def check(form):
    # Uses only control commands generated above by the live 7.40 V mission.
    source=OUT/f'{form}_commands.json'
    log=json.loads((OUT/f'{form}.json').read_bytes())
    require(log['input_sha256'][str(source)]==digest(source),'mission hash')
    meta=json.loads(source.read_bytes())
    require(meta['vin_v']==VIN and meta['form']==form,'not a 7.40 V mission')
    with (OUT/f'{form}_mission.csv').open(encoding='utf8') as f:
        trajectory=list(csv.DictReader(f))
    b=new_plant(form)
    frames=[]
    worst=0.
    count=0
    try:
        require(verify_plant(b)==log['model'],'actuator mismatch')
        with record_steps(b,frames):
            for cmd in meta['commands']:
                if not cmd:
                    b.hold()
                    continue
                s=b.step(*cmd)
                count+=1
                row=trajectory[count]
                for k,c in [('x','x_m'),('y','y_m'),('yaw','yaw_rad'),('height','height_m'),('vx','forward_m_s'),('t','time_s')]:
                    worst=max(worst,abs(s[k]-float(row[c])))
                require(int(row['fallen'])==int(s['fallen']) and int(row['virtual_contact'])==int(s['contact']),'alert mismatch')
        require(len(trajectory)==count+1 and len(frames)==4*count+1 and worst<1e-8,'mission replay mismatch')
        require(all(abs(f['time_s']-.005*i)<1e-8 for i,f in enumerate(frames)),'physics clock')
        result=dict(form=form,command_voltage_v=VIN,command_sha256=digest(source),ticks=count,
                    max_mismatch=worst,mission=stats(frames),cpu=CPU)
        write_csv(OUT/f'{form}_mission_5ms.csv',frames)
        b.reset()
        result['stand_740']=zero(b,form,'740')
        return result
    finally:
        b.close()

def zero(b,form,tag):
    frames=[]
    start=b.state()
    require(b.vin==int(tag)/100 and start['t']==0 and (start['x'],start['y'])==(0.,0.),'stand initialization')
    with record_steps(b,frames):
        for i in range(200):
            s=b.step(0.,0.,0.)
            if s['contact'] or s['fallen']:
                break
    require(len(frames)==1+4*(i+1),'zero trial steps')
    report=stats(frames)
    report.update(voltage_v=b.vin,complete=(len(frames)==801 and report['first_failure_s'] is None
                 and report['contacts']==0 and report['warnings']==0))
    write_csv(OUT/f'{form}_zero_{tag}_5ms.csv',frames)
    return report

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('form',choices=['walk','roll'])
    args=parser.parse_args()
    form=args.form
    require(memory()['available_mb']>2410,'host free memory')
    result=check(form)
    print(form,'replayed',result['mission'],'zero',result['stand_740'],flush=True)
    save(OUT/(form+'_verified.json'),result)
    gc.collect()
    require(memory()['available_mb']>2410,'host free memory before fresh zero reference')
    baseline=plant._ft_factory()(form,vin=6.)
    try:
        result['stand_600']=zero(baseline,form,'600')
    finally:
        baseline.close()
    print(form,'6 V zero',result['stand_600'],flush=True)
    save(OUT/(form+'_verified.json'),result)

if __name__=='__main__':
    main()


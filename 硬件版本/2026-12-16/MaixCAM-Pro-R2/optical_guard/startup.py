"""Revision of rejection policy. Measured brightness/geometry and pixels only.
First-frame drift diagnostic on the result from "estimate" cannot correct outputs.
"""
from task_retest import *
def screened(rgb,prior,pan,tilt,first,cal):
    pose,info,old,guard,ratio=estimate(rgb,prior,pan,tilt,first,cal)
    if guard=='ok' and first:
        # A materially better fit after moving cx indicates unresolved startup
        # inconsistency. Alternative coordinates are discarded in all cases.
        for dx in (-2.,2.):
            candidate=(cal[0]+dx,*cal[1:])
            _,alt,status,_,_=estimate(rgb,prior,pan,tilt,first,candidate)
            if status=='ok' and sum(alt[:2])>=.95*sum(info[:2]) and alt[2]*1.075<info[2]:
                guard='fit_ambiguity'
    return pose,info,old,guard,ratio

def profiles():
    ready=preflight()
    initial=(157.5,math.radians(.10),.321)
    for j,(drift,taskgain) in enumerate([(-2.5,1.),(-1.5,1.),(1.5,1.),(2.5,1.),(0.,.97),(0.,1.03),
                                         (-2.25,.97),(2.25,1.03),(-1.75,.97),(1.75,1.03)]):
        cal,g,rms,hold=scenario((arena.CX,0.,arena.HEIGHT),initial,1.,8060+j*4)
        ready.append(dict(code=f'new{drift:+g}_g{taskgain:g}',cx=float(cal[0]),pitch=float(cal[1]),h=float(cal[2]),
                     meter=g,observed_gain=taskgain,post_cx_drift=drift))
    return ready
def retest():
    opts=profiles()
    summary=[]
    for form in ('walk','roll'):
        new=[]
        with (HOME/('calibrated_'+form+'.csv')).open(encoding='utf-8-sig') as stream:original=list(csv.DictReader(stream))
        for r in original:
            if int(r['step'])>0:
                if r['xy_mm']:
                    for name in ('xy_mm','side_mm','fused_xy_mm','fused_side_mm','perturb_xy_mm','perturb_side_mm','heading_deg'):
                        r[name]=float(r[name])
                r['status']=r['guard']
                new.append(r)
        for seed in SEEDS:
            src=source(form,seed)
            with np.load(src.with_suffix('.npz')) as d:
                steps=d['frame_step']
                truth=d['trace'][steps]
                inputs=d['vision'][steps//20]
                rgb=d['rgb']
            for step,known,im,ref in zip(steps,inputs,rgb,truth):
                t,_,_,_,_,_,_,p0,p1,p2,pan,tilt=known
                prior=(p0,p1,p2)
                first=bool(step==0)
                for rec in opts:
                    code=rec['code']
                    if not first and not code.startswith('new'):continue
                    frame=radiometry(im,rec['observed_gain'])
                    cal=(rec['cx']+rec['post_cx_drift'],rec['pitch'],rec['h'],rec['meter'])
                    pose,info,old,gate,ratio=screened(frame,prior,pan,tilt,first,cal)
                    row=dict(form=form,case=code,seed=seed,step=int(step),time_s=round(t,3),old=old,guard=gate,status=gate,floor_ratio=ratio)
                    if pose is not None:
                        row.update(lane=info[0],seams=info[1],residual_mm=info[2]*1000)
                        row.update(grade(pose,(ref[1],ref[2],ref[7]),known[1:4],prior,first))
                    new.append(row)
        output('v2_'+form+'.csv',new)
        for p in opts:
            subset=[r for r in new if r['case']==p['code']]
            assert len(subset)==len(set((int(r['seed']),int(r['step'])) for r in subset))==(120 if form=='walk' else 129)
            s=summarize(subset)
            s['unsolved']=sum(r['status']=='no_solution' for r in subset)
            s['rejected']=sum(r['status'] not in ('ok','no_solution') for r in subset)
            s['ambiguity']=sum(r['status']=='fit_ambiguity' for r in subset)
            s['good_rejected']=sum(bool(r.get('xy_mm')) and float(r['xy_mm'])<=5 and r['status']!='ok' for r in subset)
            s['bad_accept_old']=sum(r['old']=='ok' and float(r['xy_mm'])>5 for r in subset)
            s['bad_rejected_additional']=s['bad_accept_old']-s['xy_mm_bad5']
            summary.append(dict(form=form,case=p['code'],**s))
    output('v2_summary.csv',summary)
    (HOME/'v2_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
if __name__=='__main__':retest()

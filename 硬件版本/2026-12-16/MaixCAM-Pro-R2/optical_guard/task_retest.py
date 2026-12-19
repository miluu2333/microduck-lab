"""Correction and rejection on held-out archived frames. Static observations only."""
from fixture import *
from check import source,grade,output,summarize

def estimate(rgb,prior,pan,tilt,first,cal):
    """Calibration result + current measurement + archived prior only."""
    cx,offset,h,gain=cal
    norm=radiometry(rgb,1./gain)
    prev=(px.CX,px.HEIGHT)
    px.CX=float(cx);px.HEIGHT=float(h)
    try:
        try:pose,info=px.locate(norm,pan,tilt+offset,prior,codec=True,tilt_prior=.0018)
        except px.FrameError:return None,None,'no_solution','no_solution',None
    finally:
        px.CX,px.HEIGHT=prev
    delta=math.hypot(pose[0]-prior[0],pose[1]-prior[1])
    heading=abs(px.wrap(pose[2]-prior[2]))
    if not np.isfinite(pose).all() or (not first and (delta>.022 or heading>.08)):
        return pose,info,'innovation','innovation',None
    # Calibrated floor reference on bottom 46 rows. A proxy, not a light sensor.
    c,s=math.cos(tilt+offset),math.sin(tilt+offset)
    down=-s-c*(V0-np.arange(194,240))/F
    depth=h/np.maximum(.01,down)
    expected=(.299*.73+.587*.93+.114)*64*np.maximum(.45,1.-.105*depth)
    luma=norm[194:,:,0]*.299+norm[194:,:,1]*.587+norm[194:,:,2]*.114
    ratio=float(np.median((luma+.5)/expected[:,None]))
    if not .955<=ratio<=1.045:reason='floor'
    elif info[0]<100 or info[1]<150 or info[2]>.004:reason='features'
    elif delta>(.009 if first else .003) or heading>.02:reason='tight_innovation'
    else:reason='ok'
    return pose,info,'ok',reason,ratio

def table():
    cases=[]
    # Both signs of 2 px, 0.10 deg and 1 mm. Fix all calibration inputs before task lookup.
    for j,g in enumerate((1.,.65,.75,.85,.95,1.05,1.10,1.25)):
        for sign in (1.,-1.):
            cases.append((f'fixed{g:g}_'+('plus' if sign>0 else 'minus'),g,g,2*sign,.1*sign,1.*sign,0.,7000+10*j+(3 if sign<0 else 0)))
    # Gain changed after preflight. No image-time re-calibration.
    for j,g in enumerate((.65,.75,.90,.95,1.05,1.10,1.25)):
        cases.append((f'drift{g:g}',1.,g,2.,.10,1.,0.,7450))
    # Unannounced post-calibration drift in the decoder. No task-time re-calibration.
    for cx in (-2.,2.):
        cases.append((f'moved{cx:+g}',1.,1.,2.,.10,1.,cx,7450))
    return cases

def preflight():
    # The calibration bench is separate from all archived task images.
    # Only the rendering side has the nominal camera in this experiment.
    ref=(arena.CX,0.,arena.HEIGHT)
    profiles=[]
    for code,cgain,tgain,cx0,p0,h0,drift,seed in table():
        supplied=(159.5+cx0,math.radians(p0),.32+h0*.001)
        est,gain,rms,hold=scenario(ref,supplied,cgain,seed)
        profiles.append(dict(code=code,observed_gain=tgain,fixture_gain=cgain,initial_cx=supplied[0],
                initial_tilt=supplied[1],initial_height=supplied[2],cx=float(est[0]),pitch=float(est[1]),
                h=float(est[2]),meter=gain,residual_px=rms,check_px=hold,post_cx_drift=drift,seed=seed))
    output('preflight.csv',profiles)
    return profiles

def run():
    profiles=preflight()
    totals=[]
    for form in ('walk','roll'):
        rows=[]
        for seed in SEEDS:
            src=source(form,seed)
            assert sha(src.with_suffix('.npz'))==load(src.with_suffix('.done.json'))['trace_sha256']
            with np.load(src.with_suffix('.npz')) as d:
                steps=d['frame_step']
                truth=d['trace'][steps]
                inputs=d['vision'][steps//20]
                rgb=d['rgb']
            for step,known,im,ref in zip(steps,inputs,rgb,truth):
                t,_,_,_,_,_,_,p0,p1,p2,pan,tilt=known
                prior=(p0,p1,p2)
                first=bool(step==0)
                for rec in profiles:
                    code=rec['code']
                    frame=radiometry(im,rec['observed_gain'])
                    cal=(rec['cx']+rec['post_cx_drift'],rec['pitch'],rec['h'],rec['meter'])
                    pose,info,old,gate,ratio=estimate(frame,prior,pan,tilt,first,cal)
                    row=dict(form=form,case=code,seed=seed,step=int(step),time_s=round(t,3),
                        old=old,guard=gate,floor_ratio=ratio)
                    if pose is not None:
                        row.update(lane=info[0],seams=info[1],residual_mm=info[2]*1000)
                        row.update(grade(pose,(ref[1],ref[2],ref[7]),known[1:4],prior,first))
                    rows.append(row)
        output('calibrated_'+form+'.csv',rows)
        for p in profiles:
            code=p['code']
            subset=[r for r in rows if r['case']==code]
            for typ in ('old','guard'):
                summary=summarize([dict(r,status=r[typ]) for r in subset])
                summary['unsolved']=sum(r[typ]=='no_solution' for r in subset)
                summary['rejected']=sum(r[typ] not in ('ok','no_solution') for r in subset)
                summary.update(dropped_good_xy=sum(r[typ]!='ok' and abs(r.get('xy_mm',1000))<=5 for r in subset),
                        floor_reject=sum(r[typ]=='floor' for r in subset),weak_reject=sum(r[typ]=='features' for r in subset),
                        innovation_reject=sum(r[typ] in ('innovation','tight_innovation') for r in subset))
                totals.append(dict(form=form,case=code,rule=typ,**summary))
        print(form,len(rows),'cases',flush=True)
    output('calibrated.csv',totals)
    (HOME/'calibrated.json').write_text(json.dumps(totals,indent=2),encoding='utf8')
if __name__=='__main__':run()

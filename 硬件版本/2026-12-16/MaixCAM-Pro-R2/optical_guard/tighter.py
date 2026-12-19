"""Preflight a smaller set of calibration corners, never use archived truth to refit."""
import check as c
import itertools
def main():
    cases=[]
    for gain in (.97,.98,.99,1.01,1.02,1.03):
        cases.append((f'gain{gain:g}',0.,0.,0.,gain))
    for group,cx,tilt,height,gains in [('tight',.05,.02,.1,[1.]),('tightgray',.05,.02,.1,[.99,1.01])]:
        for i,(x,a,h,gain) in enumerate(itertools.product((-cx,cx),(-tilt,tilt),(-height,height),gains)):
            cases.append((group+str(i),x,a,h,gain))
    totals=[]
    for form in ('walk','roll'):
        data=[]
        for seed in c.SEEDS:
            _,rows=c.experiment(form,seed,cases)
            data.extend(rows)
        c.output('detail_'+form+'.csv',data)
        for code,*_ in cases:
            totals.append(dict(form=form,case=code,**c.summarize([r for r in data if r['case']==code])))
        for prefix in ('tight','tightgray'):
            part=[r for r in data if r['case'].rstrip('0123456789')==prefix]
            summary=dict(form=form,case=prefix+'corners',**c.summarize(part))
            totals.append(summary)
            print(form,prefix,summary['xy_mm_max'],summary['perturb_side_mm_max'],summary['xy_mm_bad5'])
    c.output('tight.csv',totals)
    (c.HOME/'tight.json').write_text(c.json.dumps(dict(cases=cases,totals=totals),indent=2),encoding='utf8')
if __name__=='__main__':main()

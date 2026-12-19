"""Build compact grouped statistics from blind reference and static task replays."""
from check import *
def category(code):
    if code.startswith('fixed'):return 'fixed'
    if code.startswith('moved'):return 'shift'
    if code.startswith('drift'):return 'gain'
    if code.startswith('new'):return 'extra'
    raise ValueError(code)
def collect():
    summary=load(HOME/'summary.json')
    regular=load(HOME/'calibrated.json')
    rows=load(HOME/'v2_summary.json')
    totals=[]
    for form in ('walk','roll'):
        def group_sum(condition,rule,data):
            group=[r for r in data if r['form']==form and category(r['case'])==condition and r.get('rule','v2')==rule]
            def count(key):return sum(r.get(key,0) for r in group)
            def worst(key):return max([r[key] for r in group if r.get(key) is not None],default=None)
            return dict(form=form,condition=condition,rule=rule,tests=count('n'),
                        accepted=count('accepted'),unsolved=count('unsolved'),rejected=count('rejected'),
                        false_xy=count('xy_mm_bad5'),false_side=count('side_mm_bad5'),
                        max_xy=worst('xy_mm_max'),max_side=worst('side_mm_max'),
                        max_delta_side=worst('perturb_side_mm_max'),max_delta_xy=worst('perturb_xy_mm_max'),
                        max_fused_xy=worst('fused_xy_mm_max'),base_false=count('bad_accept_old') if rule=='v2' else None,
                        lost_good=count('good_rejected') if rule=='v2' else None)
        for use in ('fixed','gain','shift','extra'):
            if use!='extra':
                for rule in ('old','guard'):totals.append(group_sum(use,rule,regular))
            totals.append(group_sum(use,'v2',rows))
    output('groups.csv',totals)
    (HOME/'groups.json').write_text(json.dumps(totals,indent=2),encoding='utf8')
    print('dynamic',[max(r['original_dynamic_peak_mm'] for r in summary['archives'] if r['form']==f) for f in ('walk','roll')])
    print('frames',sum(r['available_frames'] for r in summary['archives']))
    for d in totals:
        print(*[d[k] if not isinstance(d[k],float) else round(d[k],5) for k in d])
if __name__=='__main__':collect()

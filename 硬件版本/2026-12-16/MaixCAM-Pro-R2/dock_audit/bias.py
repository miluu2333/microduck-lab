"""Negative control. Reuse recorded pulses from the biased estimator, retaining the true origin."""
import sys, json
sys.dont_write_bytecode=True
from replay import audit, pin_cpu, digest, DIR
if __name__=='__main__':
    result={'cpu':pin_cpu(),'replay_sha256':digest(DIR/'replay.py'),'runs':[]}
    for form in ('walk','roll'):
        trial=audit(form,variant='_bias')
        if trial['options']!={'noise_mm':0.35,'bias_mm':[8.0,0.0]}:
            raise ValueError('unexpected bias')
        result['runs'].append(trial)
        print(trial['key'],trial['total'],trial['control_max_abs_diff'],flush=True)
    (DIR/'bias.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')

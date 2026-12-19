"""Compare complete 1907 reports to 908, never score truncated clips as better."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def target_angle(clip, digest):
    path = HERE / 'references' / f'{clip}.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Changed reference: {clip}')
    with np.load(path) as data:
        # Same pre-step samples as evaluate_tracking.py, excluding two tail ticks.
        w, x, y, z = data['root_quat_w'][:-2].T
    yaw = np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    return float(np.degrees(yaw[-1] - yaw[0]))


def compare(control, candidate):
    for key in ('seed', 'reference_sha256', 'criteria', 'perturbation', 'residual'):
        if control[key] != candidate[key]:
            raise ValueError(f'Mismatched {key}')
    expected = {f'{clip}@{mu}' for clip in ('stand', 'walk_slow', 'turn_left', 'turn_right')
                for mu in ('0.27', '0.40')}
    if control['tests'].keys() != expected or candidate['tests'].keys() != expected:
        raise ValueError('Incomplete test matrix')
    rows = {}
    for case, before in control['tests'].items():
        after = candidate['tests'][case]
        clip = case.split('@')[0]
        angle = target_angle(clip, control['reference_sha256'][clip])
        row = {'target_deg': round(angle, 2)}
        for name, result in [('parent', before), ('candidate', after)]:
            if result['trials'] != 6 or len(result['trial_results']) != 6:
                raise ValueError(f'Unequal trial counts: {case}')
            complete = result['completed'] == result['trials']
            errors = [abs(t['yaw_deg'] - angle) for t in result['trial_results']]
            recovery = result['recovered'] if control['perturbation'] else None
            row[name] = dict(passed=result['motion_passed'], recovered=recovery,
                             xy_cm=round(result['xy_rmse_cm'], 3) if complete else None,
                             yaw_mae_deg=round(float(np.mean(errors)), 2) if complete else None)
        rows[case] = row
    return rows


def main(folder):
    report = {'hardware_approved': False}
    for mode in ('push', 'flat'):
        control = json.loads((HERE / f'residual_evaluations/residual_908_00400_{mode}.json').read_text())
        candidate = json.loads((folder / f'{mode}.json').read_text())
        if candidate['checkpoint_sha256'] != hashlib.sha256((folder / '00050/actor.pt').read_bytes()).hexdigest():
            raise ValueError('Candidate actor mismatch')
        report[mode] = compare(control, candidate)
    text = json.dumps(report, indent=2)
    (folder / 'comparison.json').write_text(text)
    print(text)


if __name__ == '__main__':
    main(Path(sys.argv[1]))

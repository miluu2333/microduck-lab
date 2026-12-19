"""Re-use the original release gates twice; never promote a checkpoint here."""
import json
from pathlib import Path
import sys

from summarize_turnrate import summarize


def compare(folder):
    p = json.loads((folder / 'all.json').read_text())
    j = json.loads((folder / 'all_junction.json').read_text())
    parity = p.pop('onnx_export_max_abs_error')
    baseline, parent, candidate = p
    if set(p) != set(j) or candidate != (folder / 'checkpoint.txt').read_text().strip():
        raise ValueError('Mismatched paired checkpoints')
    expected = {'stand', 'left', 'right', 'squat_then_rise'}
    for path, rows in p.items():
        if (len(rows) != 4 or {r['scenario'] for r in rows} != expected
                or any(r['trials'] != 12 for r in rows)):
            raise ValueError(f'Incomplete posture trials: {path}')
        trials = {(r['direction'], r['trial'], r['seed']) for r in j[path]}
        if len(j[path]) != 24 or trials != {
                (side, i, 9503) for side in ('left', 'right') for i in range(12)}:
            raise ValueError(f'Incomplete junction trials: {path}')
    results = {}
    for label, control in [('vs_default', baseline), ('vs_parent', parent)]:
        dest = folder / label
        dest.mkdir(exist_ok=True)
        pair = {control: p[control], candidate: p[candidate], 'onnx_export_max_abs_error': parity}
        junction = {control: j[control], candidate: j[candidate]}
        (dest / 'paired.json').write_text(json.dumps(pair, indent=2))
        (dest / 'junction90.json').write_text(json.dumps(junction, indent=2))
        results[label] = summarize(dest)
    passed = all(all(row['gates'].values()) for row in results.values())
    results.update(architecture='6.3A', hardware_approved=False,
                   decision='eligible_for_more_simulation' if passed else 'keep_baseline')
    text = json.dumps(results, indent=2)
    (folder / 'decision.json').write_text(text)
    print(text)


if __name__ == '__main__':
    compare(Path(sys.argv[1]))

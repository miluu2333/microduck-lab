"""Reproduce the B-to-J1 simulation matrix, then independently audit it."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FLAGS = ['--startup', '--reframe', '--support-odom', '--lean-recheck', '--align',
         '--station-pulse', '15', '--target-case', 'present', '--return-j1']
CASES = {'clear': [], 'hidden': ['--fault', 'hide_return_j1'],
         'dropout': ['--fault', 'return_cruise_dropout']}


def main(folder,home=False):
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / 'matrix_inputs.json'
    flags=FLAGS[:-1]+['--return-home'] if home else FLAGS
    cases={'clear':[], 'hidden':['--fault','hide_home_s'],
           'dropout':['--fault','home_depth_dropout']} if home else CASES
    inputs = dict(flags=flags, cases=cases, python=sys.version, sources={
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))})
    if manifest.exists():
        if json.loads(manifest.read_text()) != inputs:
            raise SystemExit('Python version, source or flags changed: use a new output directory.')
    elif any(folder.iterdir()):
        raise SystemExit('Untracked previous output: use a new directory.')
    else:
        manifest.write_text(json.dumps(inputs, indent=2)+'\n')
    for case, extra in cases.items():
        dest = folder / case
        if dest.exists():
            if not all((dest/p).is_file() for p in ('result.json','trajectory.npz','branch/events.json')):
                raise SystemExit(f'Incomplete {case}: preserve it separately before resuming.')
            print(f'Reusing {case}; audit will be rerun.', flush=True)
            continue
        result = subprocess.run([sys.executable,'branch_patrol.py',*flags,*extra,'--out',str(dest)],cwd=ROOT)
        if result.returncode not in (0,2) or not (dest/'result.json').is_file():
            raise SystemExit(f'{case} execution failed ({result.returncode})')
    return subprocess.run([sys.executable,'home_audit.py' if home else 'return_j1_audit.py',str(folder)],cwd=ROOT).returncode


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--home',action='store_true',help='continue past J1 to S')
    args=parser.parse_args()
    raise SystemExit(main(args.folder,args.home))

"""Audit the fixed and perturbed search matrix from completed simulation artifacts."""
import argparse
import json
import sys
from pathlib import Path

from two_branch_audit import audit

VARIANTS = ('fixed', 'yaw3', 'east5')
FIXTURES = ('B', 'A', 'absent')


def audit_matrix(base):
    results = {}
    for variant in VARIANTS:
        rows = results[variant] = {}
        for fixture in FIXTURES:
            path = base / variant / fixture
            required = ('result.json', 'trajectory.npz')
            missing = [name for name in required if not (path / name).is_file()]
            if missing:
                rows[fixture] = dict(passed=False, state='missing_artifacts', missing=missing)
                continue
            row = audit(path, fixture)
            route_log = path / 'branch' / 'events.json'
            events = json.loads(route_log.read_text()) if route_log.is_file() else []
            row['endpoint_rescans'] = [
                event for event in events if event['event'].endswith('_return_endpoint_rescan')
            ]
            row['station_results'] = [
                event for event in events if event['event'].endswith('_return_junction')
            ]
            rows[fixture] = dict(state='audited', **row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix', type=Path)
    args = parser.parse_args()
    if not args.matrix.is_dir():
        parser.error('matrix directory does not exist')
    results = audit_matrix(args.matrix)
    samples = [r for variant in results.values() for r in variant.values()]
    report = dict(passed=sum(r['passed'] for r in samples),
                  audited=sum(r['state'] == 'audited' for r in samples),
                  total=len(samples), variants=results)
    (args.matrix / 'matrix_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    for variant, rows in results.items():
        for fixture, r in rows.items():
            print(f"{variant:6s} {fixture:6s} {'PASS' if r['passed'] else '----'} "
                  f"{r.get('reason', r['state'])} (endpoint rescans: {len(r.get('endpoint_rescans', []))})")
    print(f"{report['passed']}/{report['audited']} passed, {report['total']} requested")
    return 0 if all(r['passed'] for r in samples) else 2


if __name__ == '__main__':
    sys.exit(main())

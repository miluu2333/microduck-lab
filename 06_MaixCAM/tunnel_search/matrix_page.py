"""Build one static page that points at the current simulation evidence. Offline only."""
import argparse
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VARIANTS = {'fixed': '固定布景', 'yaw3': '起步偏航 +3°', 'east5': 'B 支路加长 5 cm'}
FIXTURES = {'B': '目标在 B', 'A': '目标在 A', 'absent': '两站都无目标'}


def matrix_rows(audit):
    rows = []
    for variant, cells in audit['variants'].items():
        for fixture, cell in cells.items():
            rows.append(dict(variant=variant, fixture=fixture, passed=bool(cell.get('passed')),
                             reason=cell.get('reason', cell.get('state', '')),
                             rescans=len(cell.get('endpoint_rescans') or [])))
    return rows


def fault_rows(directory):
    data = None
    for name in ('independent_audit.json', 'home_audit.json', 'audit.json'):
        path = Path(directory) / name
        if path.is_file():
            data = json.loads(path.read_text(encoding='utf-8'))
            break
    if not isinstance(data, dict):
        return []
    return [dict(case=name, passed=bool(row.get('passed')), reason=row.get('reason', ''))
            for name, row in data.items()]


def voice_rows(report):
    if not Path(report).is_file():
        return [], ''
    data = json.loads(Path(report).read_text(encoding='utf-8'))
    rows = [dict(stats, mode=stats.get('mode', mode)) for mode, stats in (data.get('per_mode') or {}).items()]
    return rows, data.get('decision', '')


def posture_decision(path):
    if not Path(path).is_file():
        return None
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return data


def table(headers, rows):
    head = '<tr>' + ''.join(f'<th>{escape(h)}</th>' for h in headers) + '</tr>'
    body = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows)
    return f'<table>{head}{body}</table>'


def render(matrix_root, fault_dirs, voice_report, posture_path):
    audit_path = Path(matrix_root) / 'matrix_audit.json'
    if not audit_path.is_file():
        raise SystemExit(f'missing {audit_path}')
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    rows = matrix_rows(audit)
    passed = sum(r['passed'] for r in rows)

    matrix_table = table(['扰动', '目标布置', '结果', '断点/原因', '端点复查', '证据'], [
        (VARIANTS.get(r['variant'], r['variant']), FIXTURES.get(r['fixture'], r['fixture']),
         '通过' if r['passed'] else '未通过', escape(r['reason']),
         str(r['rescans']),
         f'<a href="../../{matrix_root}/{r["variant"]}/{r["fixture"]}/result.json">result.json</a>')
        for r in rows])

    fault_tables = []
    for directory in fault_dirs:
        items = fault_rows(directory)
        if items:
            fault_tables.append(f'<h3>{escape(Path(directory).name)}</h3>' + table(
                ['用例', '结果', '原因'],
                [(escape(i['case']), '通过' if i['passed'] else '未通过', escape(i['reason'])) for i in items]))

    vrows, decision = voice_rows(voice_report)
    voice_table = table(['失真', '正例', '通过', '负例', '误派单'],
                        [(escape(v['mode']), v['positives'], v['positive_ok'], v['negatives'],
                          v['false_command']) for v in vrows]) if vrows else '<p>缺少语音报告</p>'

    posture = posture_decision(posture_path)
    posture_line = ('缺少姿态决策文件' if posture is None else
                    f"decision=<b>{escape(str(posture.get('decision', posture.get('reason', '?'))))}</b>"
                    f"，hardware_approved={escape(str(posture.get('hardware_approved')))}")

    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>MicroDuck 仿真验收索引</title>
<style>body{{max-width:960px;margin:3em auto;padding:0 1em;color:#18323a;font:16px/1.6 system-ui}}
table{{border-collapse:collapse;width:100%;margin:.6em 0}}td,th{{padding:.4em;text-align:left;border-bottom:1px solid #ddd}}
a{{color:#086a67}}h2{{margin-top:2em}}</style>
<h1>MicroDuck 仿真验收索引</h1>
<p>全部为固定 MuJoCo 桌面仿真与合成录音；不是实机验收。站牌确认窗、地面/航向/停稳保护未放宽。
矩阵目录：<code>{escape(str(matrix_root))}</code></p>
<h2>扰动矩阵 {passed}/{len(rows)}</h2>{matrix_table}
<h2>故障负例（同版）</h2>{''.join(fault_tables) or '<p>未找到独立审计</p>'}
<h2>语音门槛</h2>{voice_table}<p>白名单决策：<b>{escape(decision or '?')}</b></p>
<h2>姿态候选</h2><p>{posture_line}</p>
<p><a href="../../README.md">README</a> · <a href="../../项目迭代与恢复.md">项目迭代与恢复</a></p>
</html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', default='output/generalization_v16')
    parser.add_argument('--faults', nargs='*', default=['output/v33_home', 'output/v33_align'])
    parser.add_argument('--voice', default='output/voice_noise_v2/report.json')
    parser.add_argument('--posture', default='../../07_本地仿真/maixcam_training/turnrate_runs/stable-20261210-121247/decision.json')
    parser.add_argument('--out', default='output/matrix_page')
    args = parser.parse_args()
    html = render(args.matrix, args.faults, args.voice, args.posture)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / 'index.html').write_text(html, encoding='utf-8')
    print(out / 'index.html')


if __name__ == '__main__':
    main()

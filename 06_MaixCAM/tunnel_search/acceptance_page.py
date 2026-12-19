"""Build a static, offline acceptance index; links point to original evidence."""
from pathlib import Path
from html import escape
import argparse
import json

VARIANTS = {
    'target': '红标在第二支路', 'absent': '全场无目标', 'depth_lost': '深度断流',
    'depth_replayed': '深度帧重放', 'blocked': '前方受阻', 'bad_marker': '回程编号不符',
    'rgb_lost': 'RGB 断流', 'dark_rgb': '镜头全黑', 'rgb_transient': '仅一帧疑似红标',
    'cancel': '行进中取消',
}


def load(root, name):
    path = Path(root) / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def table(headers, rows):
    head = '<tr>' + ''.join(f'<th>{escape(h)}</th>' for h in headers) + '</tr>'
    body = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows)
    return f'<table>{head}{body}</table>'


def render(root):
    scenarios = load(root, 'scenarios/index.json')
    speech = load(root, 'challenge.json')
    wav = load(root, 'wav_session.json')
    if scenarios is None:
        raise SystemExit(f'missing {Path(root) / "scenarios/index.json"}')
    passed = sum(r['pass'] for r in scenarios)
    html = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>MicroDuck 桌面验收</title><style>body{max-width:900px;margin:3em auto;padding:0 1em;'
            'color:#18323a;font:16px/1.6 system-ui}table{border-collapse:collapse;width:100%}'
            'td,th{padding:.45em;text-align:left;border-bottom:1px solid #ddd}a{color:#086a67}'
            'h2{margin-top:2em}figure{margin:0}img{width:min(100%,500px)}</style>'
            '<h1>MicroDuck 桌面验收</h1><p>仅模拟场地与合成录音。位置是真值网格，步数不是实物落脚；'
            '此页不证明真机可行。</p>')
    html += f'<h2>十场景任务矩阵 {passed}/{len(scenarios)}</h2>'
    html += table(['场景', '结果', '原因', '模拟步', '原始记录'], [
        (VARIANTS.get(r['scenario'], r['scenario']), r['status'], r['reason'], r['steps'],
         f'<a href="scenarios/{r["scenario"]}/mission.json">日志</a>')
        for r in scenarios])
    if (Path(root) / 'scenarios/target/route.svg').is_file():
        html += ('<h2>看看鸭子走了哪条路</h2><figure>'
                 '<img src="scenarios/target/route.svg" alt="先检查西侧死端，回到岔口，再去东侧红标">'
                 '<figcaption>从绿色起点出发，先走无目标支路，再回岔口前往红色终点。</figcaption></figure>')
    if speech is not None:
        html += '<h2>20 条未见负例：哪些会被误当指令？</h2>' + table(
            ['录音内容', '小模型', 'Whisper 白名单'],
            [(escape(r['text']), r['kernel'], r['whisper']) for r in speech['rows']
             if r['kernel'] != 'reject' or r['whisper'] != 'reject'])
        html += '<p>因此小模型不用于派单。<a href="challenge.json">全部逐条转写</a></p>'
    if wav is not None:
        html += '<h2>一次连续的语音会话</h2>' + table(
            ['识别文本', '同一任务状态'], [(escape(r['transcript']), r['status']) for r in wav['audio']])
        html += f'<p>最终：{wav["end"]["status"]}，第 {wav["end"]["steps"]} 个模拟步。'
        html += '<a href="wav_session.json">任务 ID 及记录</a>。语音不是急停。</p>'
    html += '</html>'
    return html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='output/acceptance_v1', help='directory with scenarios/index.json')
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / args.root
    html = render(root)
    out = Path(__file__).parent / (args.out or args.root)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'index.html').write_text(html, encoding='utf-8')
    print(out / 'index.html')


if __name__ == '__main__':
    main()

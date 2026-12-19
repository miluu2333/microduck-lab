"""Build an offline index from a completed sensor matrix."""
import argparse,json,html,re
from pathlib import Path

def build(d):
    rows=json.loads((d/'matrix.json').read_text());page=['<!doctype html><meta charset=utf-8><title>MicroDuck 相机与深度验收</title><style>body{max-width:900px;margin:2em auto;font:17px/1.6 system-ui;color:#203638}article{border-top:1px solid #ccc;padding:1em 0}img{width:192px;vertical-align:middle;margin:0 12px 0 0}</style><h1>MicroDuck｜T 形通道相机与深度验收</h1><p>相机像素、编号识别、近景 RGB-D 复核及障碍检查。已知路段控制使用真实仿真位置；观察架理想稳像。不是未知地图或实机验收。</p>']
    for r in rows:
        k=r['case'];src=d/k;obs=json.loads((src/'observations.json').read_text());s=[a for a in obs if 'sign' in a][-1];pics=[src/f"sign-{s['steps']}.png",*sorted(src.glob('candidate-*.png'))[-1:]]
        page+=['<article><b>'+html.escape(k+' · '+r['status']+' / '+r['reason'])+'</b><br>'+''.join(f'<img src="{p.relative_to(d).as_posix()}" alt="模拟传感器截图">' for p in pics)+f'<p>已确认落脚 {r["steps"]} 次；读牌：'+html.escape(' → '.join(n or '未识别' for n in r['signs']))+f'。<a href="{k}/mission.json">任务记录</a> · <a href="{k}/observations.json">传感器记录</a></p></article>']
    text=''.join(page);assert all((d/k).is_file() for k in re.findall(r'(?:src|href)="([^"]+)"',text));(d/'index.html').write_text(text,encoding='utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);build(p.parse_args().folder)

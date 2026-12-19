"""Offline reviewer for completed edge-gaze matrices; no simulation state edits."""
import argparse,html,json
from pathlib import Path

def report(root):
    page=['<!doctype html><meta charset=utf-8><title>MicroDuck 驻站视觉复核</title><style>body{max-width:920px;margin:2em auto;font:17px/1.6 system-ui} img{width:150px} article{border-top:1px solid #bbb;padding:1em 0}</style><h1>MicroDuck｜边缘取景与到站复核</h1><p>边框仅用于转动镜头。中心误差为仿真轨迹审计，不替代视觉到站判定。</p>'];links=[]
    for sub in ('gate1','holdout1'):
        for row in json.loads((root/sub/'matrix.json').read_text()):
            name=row['case'];folder=root/sub/name;page.append(f'<article><b>{html.escape(name)}：{html.escape(row["reason"])}</b> · 中心误差 {row["center_cm"]} cm · 短移 {row["pulses"]} 次<br>');pics=[]
            for pat in ('lock.png','look0/up_diagonal.png','look0/up_edge1.png','look1/up_verify*.png'):
                matches=sorted(folder.glob(pat));pics.extend(matches[-1:])
            for p in pics:
                rel=p.relative_to(root).as_posix();links.append(rel);page.append(f'<img src="{rel}" alt="{p.stem}">')
            for f,label in [('result.json','事件'),('adjust.json','微调记录'),('trajectory.npz','轨迹')]:
                if (folder/f).is_file():
                    rel=(folder/f).relative_to(root).as_posix();links.append(rel);page.append(f' <a href="{rel}">{label}</a>')
            page.append('</article>')
    assert all((root/p).is_file() for p in links);(root/'index.html').write_text(''.join(page),encoding='utf8');print(len(links),'links')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);report(p.parse_args().folder)

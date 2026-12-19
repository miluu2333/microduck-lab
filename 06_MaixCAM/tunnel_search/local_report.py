"""Build an offline report using the original navigation traces and PNGs."""
import argparse,json,html,re
from pathlib import Path

def build(d):
    rows=json.loads((d/'matrix.json').read_text());page=['<!doctype html><meta charset="utf-8"><title>MicroDuck 局部导航验收</title><style>body{max-width:980px;margin:2em auto;font:17px/1.6 system-ui;color:#203638}article{border-top:1px solid #ccc;padding:1em 0}img{width:192px;vertical-align:middle;margin:0 12px 0 0}</style><h1>MicroDuck｜不读取检查点坐标的通道导航</h1><p>九个固定仿真案例，不是实机成功率。控制依据：已知初始朝向、陀螺积分、侧墙深度、触地事件及相机编号。轨迹图使用机身真值，仅供审计。</p>']
    for r in rows:
        k=r['name'];folder=d/k;m=json.loads((folder/'mission.json').read_text());f=m.get('finding');pics='' if not f else ''.join(f'<img src="{k}/{n}" alt="红标复核帧">' for n in f['frames']);page+=[f'<article><b>{k} · {r["status"]} / {r["reason"]}</b><p>{r["steps"]} 次落脚。读牌：'+html.escape(' → '.join(n or '未识别' for n in r['signs']))+f'。</p>{pics}<p><a href="{k}/route.svg">轨迹</a> · <a href="{k}/mission.json">任务报告</a> · <a href="{k}/receipts.json">落脚记录</a></p></article>']
    text=''.join(page);assert all((d/k).is_file() for k in re.findall(r'(?:src|href)="([^"]+)"',text));(d/'index.html').write_text(text,encoding='utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);build(p.parse_args().folder)

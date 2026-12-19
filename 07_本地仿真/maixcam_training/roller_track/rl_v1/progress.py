from pathlib import Path
import json,re,datetime
root=Path(__file__).resolve().parent
rows=['# MaixCAM Duck · 2 m/s 轮滑赛道进度','','本地检查时间：'+datetime.datetime.now().isoformat(timespec='seconds'),'','**目标尚未验收**：原 Unity Track0，按序 28 个检查点，完整 49.41555 m ≤24.7078 s。无跌倒、出界、漏点、捷径，视觉闭环，另核验持续巡航。仅仿真。','','## 已核实的起点','','[10 项奖励和 20 项环境测试](test2.log)通过；[64 环境 × 5 轮技术验证](verified.txt)通过，教师输出最大偏差 8.3e-7。初始训练不是速度达标证明。原 STATUS.md 和 REPORT.md 是旧 Harness 的交接记录。','','## GPU 日志（编号从 0 开始）','']
for f in sorted(root.glob('runs/*/train.log')):
    text=f.read_text(errors='replace'); it=re.findall(r'Learning iteration\s+(\d+/\d+)',text); ck=f.with_name('checkpoint.txt'); rows.append(f'- [{f.parent.name}]({f.relative_to(root).as_posix()})：最近迭代编号 '+(it[-1] if it else '未见迭代')+('，记录的模型路径：'+ck.read_text().strip() if ck.exists() else '，尚无最终检查点路径'))
rows+=['','## DeepSeek Harness 并行模块','']
for folder in sorted((root/'team').iterdir()):
    if not folder.is_dir(): continue
    src=folder/(folder.name+'.py'); status=folder/'STATUS.md'; events=folder/'events.ndjson'
    if not events.exists(): continue
    meta=json.loads(events.open(encoding='utf-8').readline());rows.append(f'- [{folder.name}](team/{folder.name}/'+('STATUS.md' if status.exists() else 'TASK.md')+')：'+('已有源文件，需核实测试' if src.exists() else '待交付源文件')+' · '+meta.get('sessionId',''))
(root/'PROGRESS.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')

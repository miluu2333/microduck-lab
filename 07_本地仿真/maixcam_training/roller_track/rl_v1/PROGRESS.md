# MaixCAM Duck · 2 m/s 轮滑赛道进度

本地检查时间：2026-12-14T19:40:59

**目标尚未验收**：原 Unity Track0，按序 28 个检查点，完整 49.41555 m ≤24.7078 s。无跌倒、出界、漏点、捷径，视觉闭环，另核验持续巡航。仅仿真。

## 已核实的起点

10 项奖励和 20 项环境测试（本机 `test2.log`）通过；[64 环境 × 5 轮技术验证](verified.txt)通过，教师输出最大偏差 8.3e-7。初始训练不是速度达标证明。原 STATUS.md 和 REPORT.md 是旧 Harness 的交接记录。

## GPU 日志（编号从 0 开始）

- candidate-20261214-193728（本机 `runs/candidate-20261214-193728/train.log`）：最近迭代编号 31/100，尚无最终检查点路径
- smoke-20261214-193326（本机 `runs/smoke-20261214-193326/train.log`）：最近迭代编号 4/5，记录的模型路径：logs/rsl_rl/microduck_roller_course/2026-12-14_19-34-26_smoke-20261214-193326/model_4.pt

## DeepSeek Harness 并行模块

- [domain](team/domain/STATUS.md)：已有源文件，需核实测试 · session-93c81c8c-9aeb-4420-a002-b9d33def89ee
- [gait](team/gait/STATUS.md)：已有源文件，需核实测试 · session-adbd47c1-321c-44f0-a1ac-21b26272d624
- [judge](team/judge/STATUS.md)：已有源文件，需核实测试 · session-03a0d024-d764-41f4-adcd-7cab55b0aa79
- [speed](team/speed/STATUS.md)：待交付源文件 · session-96365f8d-ec8b-42ee-bf92-17e9f1be8977
- [unity](team/unity/STATUS.md)：待交付源文件 · session-55b9c4b7-7ba9-4e20-9009-df316b1b2430
- [vision](team/vision/STATUS.md)：待交付源文件 · session-940dcc01-b6aa-4d25-8c26-095a53b5fc7f

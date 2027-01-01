# MicroDuck 实验室

**[下载 R23C H5 平衡续训包](https://github.com/miluu2333/microduck-lab/releases/download/r23c-h5-balance/R23C-H5-Balance.zip)** · [换机与备份](15_双形态具身控制/r23c_balance_h5/README.md) · [起伏地面复测](15_双形态具身控制/r23c_balance_h5/v12/robust/head_v2/起伏地面复测.md)

H5 保持 3050 双腿网络固定，从 H3 头颈平衡参数开始，初始进度 0 / 128 对。Windows 使用 Python 3.12 x64，解压后运行 `.\R23C.cmd setup`。首次需联网获取 Pollen 底模，按 SHA-256 还原 3050 及 H3 文件。安装完成后由你手动运行 `.\R23C.cmd train`。H4 起身和 H5 平衡使用独立目录和进度包。

**[下载 R23C H4 续训包](https://github.com/miluu2333/microduck-lab/releases/download/r23c-h4-103/R23C-H4-103.zip)** · [换机操作](15_双形态具身控制/r23c_balance/README.md) · [停训记录](15_双形态具身控制/R23C-训练交接-20270101.md)

已保存 103 / 149 个起点，下一项是第 104 个。Windows 解压后执行 `.\R23C.cmd setup` 只做安装和自检。继续训练、导出和恢复进度的命令见换机操作。此包仅覆盖 R23C 头颈辅助起身仿真。

## 历史资料

2026-12-20 的工程存档。先看 [个人知识库](https://github.com/miluu2333/engineering-knowledge-base) 里的推导、实验记录和项目边界，再按这里的路径定位源码。各目录的测试日期、仿真条件和硬件版本不同。

| 需要复核的问题 | 入口 |
|---|---|
| 机身的指令在哪里解析？ | [板端应用](06_MaixCAM/device/microduck_app) · [入口](06_MaixCAM/device/microduck_app/main.py) · [通信协议](06_MaixCAM/protocol.py) |
| 舵机、串口和实时控制怎样配合？ | [servo_rt](06_MaixCAM/servo_rt) · [桥接](06_MaixCAM/servo_bridge) · [台架](06_MaixCAM/device/bench) |
| 如何在电脑上复查仿真？ | [装配模型与实验](07_本地仿真/maixcam_training) · [仿真场景](07_本地仿真/maixcam_training/scene_maixcam.xml) · [奖励调试](07_本地仿真/reward_gui) |
| 视觉、建图与机器人行为怎样连接？ | [深度视觉](14_深度视觉建图) · [双形态控制](15_双形态具身控制) · [隧道搜寻](06_MaixCAM/tunnel_search) |
| 怎样追踪训练的本地改动？ | [单腿训练覆盖文件](01_官方仓库/microduck_rl) · [独立复刻](运控论文复现/03_核心算法复刻) · [报告](运控论文复现/04_笔记与报告) |
| 继续开发无头十轴起身（2026-12-24 交接） | [交接文档](15_双形态具身控制/headless_getup/HANDOVER.md) · [实验目录](15_双形态具身控制/headless_getup/README.md) |
| 哪些设计可以恢复？ | [背架、打印件与检查工具](06_MaixCAM/hardware) · [电路版本与辅助程序](硬件版本) · [J2/J7 工程](硬件版本/2026-12-17/MaixCAM-Pro-J2复位) |
| 怎样查看整理过的资料范围？ | [文件清单与验证说明](存档说明.md) |

可编辑总装与配合说明见 [机背支架](06_MaixCAM/hardware/背部装配-FreeCAD/FT-20261216/安装说明.md) 和 [双传感器头部 V2](06_MaixCAM/hardware/FT-Head-RGBD/v2/试装说明-V2.md)。两版参考外壳日期不同，试装前先读各自的适用范围。

[打印件来源](05_打印件/00_来源与打印说明.md) 记录了原电脑中的外部模型。本库包含自制的 [头部试配件](06_MaixCAM/hardware/FT-Head-RGBD/v2/01-Print) 和背架试装件。

### 使用边界

- 单腿训练目录保存相对上游 [microduck_rl 固定版本](https://github.com/pollen-robotics/microduck_rl/tree/0daab160d3fb1c2cbaba16a4a19052f36709dd9e) 的本地改动及辅助脚本。需要完整工程时在对应上游版本中对照合并。MuJoCo Studio 仅存翻译、补丁和构建入口。
- 随附板端选用的 velstand 模型、仿真网格和部分评估结果。大模型、全部中间权重、运行环境、原始相机与语音数据、重复的渲染帧和整机发布包保留在原电脑或上游。
- 电路副本清理了编辑账号元数据。接线、供电、关节限位和零位以对应版本复核为准。历史测试通过不代表当前实物通过验收。
- 本次是归档与文件核验，未运行训练、实机控制或投板。

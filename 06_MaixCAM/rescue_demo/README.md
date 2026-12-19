# Micro Duck 异构搜救演示（仅观测，不执行动作）
在本目录用 Python 3 运行。保留相邻 device/microduck_app/track_vision.py 路径。无第三方计算依赖；真相机入口需要板上 MaixPy。未改动已安装 APP。

- `python rescue.py mission`：单进程两个逻辑节点交接；不是联网派单。
- `python rescue.py base`：机身姿态输入有效性与动作意图占位，不是平衡控制器。板载 IMU 若在转动的头部，不可直接当躯干姿态。
- `listen`、`sound`、`rgb`、`tof`、`thermal`：同一命令换模式名。依次输入归一化音频采样、模块方向/置信度、RGB888、三个扇区深度毫米、温度矩阵。`--input FILE` 替换内置测试数据，格式见 fixture()。单麦只报能量事件，不能识别求救内容；sound 不从单通道音频解算方向。ToF 仅报告候选扇区，不证明可通行；热源不等于人体。RGB 是红标，不是通用 VLA。
- `python test_demo.py`：回归与异常分支。`python rescue.py experiment`：固定随机种子对照。
- 两终端：先 `python peer.py receiver` 再 `python peer.py sender`，默认本机。真板测试仅在可信专用 Wi-Fi：PC receiver 加 `--host 电脑热点IP`，板端 sender 加 `--camera --host 电脑热点IP`。先退出占用摄像头的 APP；仅发一帧识别结果，未提供控制命令或认证；勿暴露公网。未在实板验收。

## 论文与实验边界
1. Gerkey & Matarić, A Formal Analysis and Taxonomy of Task Allocation in Multi-Robot Systems, 2004，https://doi.org/10.1177/0278364904045564 。本框架按任务需求筛选能力，模拟一次一项任务、一项给一只鸭。experiment 对照固定顺序与就近分配：100 个配对种子，每次 30 个任务、一维位置 0–20，报告总行程均值。体现分类和分配思想，并非复现论文性能或分布式拍卖。
2. Burgard 等, Coordinated Multi-Robot Exploration, 2005，https://doi.org/10.1109/TRO.2004.839232 。下一步把多只模拟鸭放入有岔路的栅格地图：对比各自选最近未探索边界与考虑队友选择、降低重叠区域收益；相同地图、初始点、传感半径，测达到 90% 可达面积所需时间、重复覆盖率及通信量。未知区不等于可行走区。目前未实现这一实验。

本版属于异构多机器人协作。要论证去中心化群体智能，还需让节点仅靠局部消息各自决策，与集中分配基线比较，并加入丢包和节点退出。模拟路径长度不代表双足实际耗电。

## 阵列寻声（预留，默认关闭）
默认节点不注册 `sound`。单麦事件仅触发复核，不指示前进方向。`python rescue.py sound` 返回 `not_connected` 和空方位。将来阵列驱动在适配层提供 `deg`（机身前方为 0°，左负右正）、`confidence`（0–1），再启用该能力。experiment 中的 sound 是虚拟任务种类，不代表实机已安装。

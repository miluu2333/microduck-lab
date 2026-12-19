"""duckvis —— MicroDuck 视觉建图管线（PC 端）。

模块
----
types   内参/位姿/帧等基础类型
sim     合成场景、光线投射渲染、步态抖动模型
sources 数据源（合成 / 回放 / 实时）
proto   板端↔PC 传输协议
icp     深度 ICP 里程计
stabilize 姿态滤波与稳像
depth   深度处理与点云
map2d   2D 占据栅格
map3d   3D 体素/点云地图
pipeline 总装
metrics 指标
nav     规则 / VLM / VLN 决策层
viz     面板与视频
"""

from .types import Frame, Intrinsics, Pose

__all__ = ["Frame", "Intrinsics", "Pose"]
__version__ = "0.1.0"

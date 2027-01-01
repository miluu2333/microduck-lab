# R23C H4 来源与适用范围

本包用于非商业机器人仿真研究。各部分保留原有来源和许可。此说明仅针对本包。

| 内容 | 来源、改动及随附文件 |
| --- | --- |
| 机身几何与 22 个碰撞网格 | 感谢 [Pollen Robotics 的 Microduck](https://github.com/pollen-robotics/microduck_rl) 和 [机械行者Robo 的飞特版复刻 CAD](https://github.com/fanhao375/microduck-replica-cad#声明与许可)。图纸与说明书著作权归机械行者Robo。R23C 调整了躯干、背板和安装结构，转为仿真网格并筛选接触件。衍生几何按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 共享，须保留署名、非商业使用、以相同方式共享。见[模型说明](licenses/microduck_rl-LICENSE-MODELS.md)及[复刻项目声明](licenses/replica-LICENSE.txt)。 |
| V11R 起身网络 | 基于 Pollen Robotics [microduck-policies 的 alpha_stand.onnx](https://huggingface.co/pollen-robotics/microduck-policies/tree/9a27b7ae49d1d1fadfaeb8e0a4a783514319d8dc)，上游 SHA-256 为 `1569268713e40deea795dd2922dba50d3621e15a872855408b6b1b125b1c094b`。本工程加入起身动作、阶段切换及 36 维循环状态，导出为 R23C 专用 ONNX。上游策略采用 [Apache-2.0](licenses/microduck_rl-LICENSE)。 |
| 舵机参数 | LuwuDynamics [xgoduck_rl](https://github.com/LuwuDynamics/xgoduck_rl) 的 1910 M6 参数按原字节保留。[固定来源与摘要](licenses/hd1910/README.md) · [Apache-2.0](licenses/hd1910/LICENSE)。 |
| 训练记录与移植 | miluu2333 / MicroDuck，H3 搜索记录、H4 第 103 个起点后的进度和 6 份更新来自本地实验。公共包适配了文件路径、资源限制和仅起身的会话。原始训练核心保留字节校验。 |
| 未打包 | [microduck-training](https://huggingface.co/pollen-robotics/microduck-training) 的训练检查点与本地 3050 平衡网络均未随附。H4 起身续训不调用它们。Python 依赖在接手的机器上从 PyPI 安装。 |

本工程独立于上述项目与硬件厂商。仿真结果不代表实机测试结论。

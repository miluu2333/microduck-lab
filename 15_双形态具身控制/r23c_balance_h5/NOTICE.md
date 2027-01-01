# R23C H5 来源与适用范围

本包用于非商业机器人仿真研究。各部分保留原有来源和许可。此说明仅针对本包。

| 内容 | 来源、改动及随附文件 |
| --- | --- |
| 机身几何与 22 个碰撞网格 | 感谢 [Pollen Robotics 的 Microduck](https://github.com/pollen-robotics/microduck_rl) 和 [机械行者Robo 的飞特版复刻 CAD](https://github.com/fanhao375/microduck-replica-cad#声明与许可)。图纸与说明书著作权归机械行者Robo。R23C 调整了躯干、背板和安装结构，转为仿真网格并筛选接触件。衍生几何按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 共享，须保留署名、非商业使用、以相同方式共享。见[模型说明](licenses/microduck_rl-LICENSE-MODELS.md)及[复刻项目声明](licenses/replica-LICENSE.txt)。 |
| V11R 起身网络 | 基于 Pollen Robotics [microduck-policies 的 alpha_stand.onnx](https://huggingface.co/pollen-robotics/microduck-policies/tree/9a27b7ae49d1d1fadfaeb8e0a4a783514319d8dc)，上游 SHA-256 为 `1569268713e40deea795dd2922dba50d3621e15a872855408b6b1b125b1c094b`。本工程加入起身动作、阶段切换及 36 维循环状态，导出为 R23C 专用 ONNX。上游策略采用 [Apache-2.0](licenses/microduck_rl-LICENSE)。 |
| 舵机参数 | LuwuDynamics [xgoduck_rl](https://github.com/LuwuDynamics/xgoduck_rl) 的 1910 M6 参数按原字节保留。[固定来源与摘要](licenses/hd1910/README.md) · [Apache-2.0](licenses/hd1910/LICENSE)。 |
| H3 与 H5 | miluu2333 / MicroDuck。头颈控制器与试验记录来自项目，随附 H3 组合起身网络、平衡反馈参数、配对结果和复测实现。Windows 入口独立于 H4。H5 发布时尚未训练。 |
| 平衡底模 | 见 [Pollen Robotics 的 microduck-training](https://huggingface.co/pollen-robotics/microduck-training/tree/f6514b130383bca68e1ff456e398e0915849364f/bundles/velstand/j3tf601c_2999)。发布包没有附带原始底模、完整 3050 检查点、3050 ONNX 或 H3 平衡 ONNX。包内包含本项目从 2999 到 3050 的训练差量、容器变更及已清空基础网络张量的计算图模板。首次安装需从上述来源单独获取底模，使用时遵守其适用条款。本项目不授予上游权重的再分发许可。 |
| 仿真依赖 | 仿真参考 [Pollen Robotics 的 microduck_rl](https://github.com/pollen-robotics/microduck_rl) 和 [MJLab](https://github.com/mujocolab/mjlab)。各依赖在本机独立安装，沿用各自许可，未包含第三方虚拟环境。 |

本项目独立于上述项目和硬件厂商。所有评估仅适用于指定仿真配置。请保留本说明及 licenses 目录。

# MicroDuck R23C · H4 起身续训包

**从 103 / 149 继续。** 这是 R23C 完整头颈、小电池的仿真实验。H3 是当前复测基线，H4 只调整反乌龟时头颈配合髋关节的反馈矩阵。还没有 H4 最终成绩。没有实机控制功能。

[下载独立 ZIP](https://github.com/miluu2333/microduck-lab/releases/download/r23c-h4-103/R23C-H4-103.zip) · [训练记录](https://github.com/miluu2333/microduck-lab/blob/main/15_双形态具身控制/R23C-训练交接-20270101.md) · [来源与许可](NOTICE.md)

## 换一台 Windows 电脑

将 ZIP 完整解压到可写目录，在有 `R23C.cmd` 的文件夹中打开终端。需要 64 位 Python 3.12 和联网安装依赖的权限。无需 GitHub 登录、管理员权限、显卡或板子。若系统限制运行 Python，请换到允许运行的环境。

**第一步，安装依赖并自检。** 这一步只在当前文件夹建虚拟环境，不会开训。

```powershell
.\R23C.cmd setup
```

刚解压的版本应显示 `103/149`、`updates=6`、`eligible=38`、`pending=[125490, 125499]`，下一项为 `start=104  block=172602`。这里的 103 是已处理的起点数量。检查包括原始文件校验、重建六次更新、编译碰撞场景和一次 V11R 前向推理。再次检查可用 `.\R23C.cmd check`。

**第二步，需要续训时手动运行。** 如果有上次带走的进度包，先按下一节恢复。

```powershell
.\R23C.cmd resume --shared-pc
```

首次运行会把原始断点复制到 `runs/h4`，以后自动接着该目录跑。单进程、一个原生 MuJoCo 环境、CPU 推理。共享机模式没有温度读数，目标占用为一个逻辑核的 10%，短时可波动。Windows 下仍检查系统负载与内存。若终端提示 `quiet: RAM` 或 `desktop busy`，正在等资源恢复。若机器有持续更新的温度文件，可改用 `.\R23C.cmd resume --sensor "E:\monitor\cpu.txt"`，目标为单核 25%。文件应在 70 秒内更新，UTF-8，每行格式如 `CPU 53.0 °C`，温度失效或过高时暂停。

**第三步，下机前带走进度。** 在训练窗口按一次 Ctrl+C，等进程退出。程序按完整起点保存，做到一半的起点会重新跑。另一个停法是在包根目录创建空文件 `STOP`，下次确认要续训时移走自己创建的标志。

```powershell
.\R23C.cmd pack
```

把输出的 **`R23C-progress-*.zip`** 复制到自己的 U 盘或存储空间，确认文件已保存再下机。这个小包只包含进度，不含 Python 环境。不要只留下 `rise_0006.json`，否则会丢失待合并样本。

## 恢复带走的进度

在全新解压的目录先运行 `.\R23C.cmd setup`，再执行以下命令。把路径换成带回来的实际进度包。恢复步骤会检查历史并拒绝覆盖已有 `runs/h4`。

```powershell
.\R23C.cmd restore "E:\R23C-progress-实际文件名.zip"
.\R23C.cmd check
.\R23C.cmd resume --shared-pc
```

## 训练边界

- 断点原件位于 [paused_h4](v12/robust/head_v2/paused_h4/)。最终完成的标志是 `runs/h4/updates.json` 中的 `status` 变为 `complete` 且自检通过。保留 H3，单独复测 H4 后再判断是否采用。
- 入口 [h4.py](h4.py) 使用原始 [retry_fit.py](v12/robust/retry_fit.py) 的训练和校验逻辑。配套运行时只实例化 V11R。原始记录中 `velstand` 保留为历史配置标识。没有包含 3050 平衡网络、行走训练、MJLab 全工程、板端标定、个人配置与纯显示网格。
- [scene.xml](model/scene.xml) 与 [robot.xml](model/robot.xml) 保留原字节。使用 `r23c.replay_model()` 移除纯显示网格并保留碰撞体编号。直接在图形查看器打开完整 XML 会缺少显示资产。请走本包入口。
- 可直接用同版本的 Python 虚拟环境执行 `python -m pip install -r requirements-replay.txt`，再用 `python h4.py check` 等同名子命令。已验证 Windows x64，其他平台需复核数值一致性。改模型、训练逻辑或种子时另开实验目录，保留原始包与进度。

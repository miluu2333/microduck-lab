# FT 双形态 RGB 巡线与停车

**[独立留出验证](holdout/README.md) 8 / 8 组通过。** 同一 6 V FT 模型下的四个新种子分别用于两种形态，535,540 个原生采样点无超限。全程横偏峰值为步行 3.870、轮滑 3.556 mm。详见分组图（本机 `holdout/独立留出验证.png`）与逐组原始计分（本机 `holdout/summary.json`）。下文展示开发与失败记录，留出复核单独归档。

**开发组的步行、轮滑各一圈在完整联合链下均满足 5 mm 上限。** 这是固定场景的仿真结果，不代表实机性能。见联合验证图（本机 `视觉联合验证.png`）。

这是脱离原 Pilot 控制器的独立离线试验。相机帧来自原工程的 `arena.camera`。位置、绝对偏航与世界系线速度的仿真真值不作为输入。相机渲染和独立评分仍要使用物理状态。没有修改板卡、原控制工程、赛道或物理模型。

## 核心结果

[全部试验与失败记录](实测.md) · [逐组 CSV](实测.csv) · 直接关节控制图（本机 `视觉闭环全圈.png`） · 75 Hz 整数队列图（本机 `视觉与整数队列.png`） · 文件校验（本机 `SHA256.txt`）

| 仿真入口 | 形态 | 正向过线 s | 全圈峰值 mm | 全圈 RMS mm | 过线后半径峰值 mm |
|---|---|---:|---:|---:|---:|
| 原 Pilot 合成 RGB 基准 | 步行 | 30.46 | 134.297 | 58.514 | 未测 |
| 原 Pilot 合成 RGB 基准 | 轮滑 | 51.34 | 86.481 | 37.342 | 未测 |
| 直接关节控制 fast | 步行 | 217.04 | 3.911 | 1.397 | 2.262 |
| 直接关节控制 fast | 轮滑 | 155.20 | 3.689 | 1.335 | 3.406 |
| 直接关节控制 standard，平滑修正 | 步行 | 362.98 | 3.405 | 1.103 | 2.352 |
| 直接关节控制 standard，平滑修正 | 轮滑 | 179.76 | 3.491 | 1.255 | 3.611 |
| 75 Hz 整数指令，mix6 | 步行 | 360.48 | 3.777 | 1.185 | 1.975 |
| 75 Hz 整数指令，mix6 | 轮滑 | 304.16 | 3.396 | 1.174 | 3.028 |
| JPEG、惯性与关节测量加噪，75 Hz 整数队列 | 步行 | 362.82 | 3.815 | 1.191 | 3.063 |
| JPEG、惯性与关节测量加噪，75 Hz 整数队列 | 轮滑 | 293.10 | 3.903 | 1.242 | 2.280 |

采用 JPEG、测量噪声和整数队列的联合验证（本机 `视觉联合验证.png`）

这些记录来自固定场地和已知几何。快速档也明显慢于原控制器，原综合任务 260 秒总时限并不适用于所有候选。本次独立计时以首次正确越过原起点为准。原始基准见 步行（本机 `../line_precision/camera_walk.json`） 和 轮滑（本机 `../line_precision/camera_roll.json`）。

**传感器与控制的边界**

1. 原工程 pilot.py（本机 `../../../MicroDuck/15_双形态具身控制/pilot.py`） 的 `_sense` 调用 arena.py（本机 `../../../MicroDuck/15_双形态具身控制/arena.py`） 的射线渲染。原生 RGB 为 320×240，水平视场角 82°，10 Hz。中心位于躯干水平坐标，固定高度 0.32 m，光轴随云台俯仰和偏航变化。模型忽略相机滚转、真实光心平移、镜头畸变与曝光。它与头部 MuJoCo 渲染及实体摄像头有差别。
2. [pixels.py](pixels.py) 从原始图分出亮色赛道双边和地砖接缝。利用跑道宽度 128 mm、0.5 m 格距和标定内参反投影，用像素量化宽度估计每条法向残差的权重。迭代求解平移与绕竖轴旋转，抗扰动配置还联合修正光轴倾斜。定位需要已知跑道形状与地面纹理，不代表仅一条白线、陌生地面或未知跑道也能达到相同精度。
3. [odometry.py](odometry.py) 只接收图像、头部四关节编码器值、原模型 `imu_ang_vel`、`imu_accel` 和控制时钟。关节读数对应四个驱动关节的位置传感器假设。陀螺积分给出相对姿态，IMU 比力扣除重力并补偿安装位置与躯干基准点之间的转动。每个图像时刻用图像位置、航向创新修正惯性估计。没有使用 `imu_lin_vel`、`orientation`、ToF、世界位置、真值速度或原 Pilot 的投影坐标。初始条件为原静止直立姿态，首帧视觉先验故意设为 x=5 mm、y=−3 mm、偏航 0.007 rad。第一帧必须能定位。
4. [visual_run.py](visual_run.py) 的控制器 `MeasuredPolicy` 仅接收视觉惯性估计帧。物理真值只在生成原 RGB、接触与跌倒退出、独立判圈和评分时读取。每个 20 ms 控制调用含四次原生 BAM 更新和 5 ms MuJoCo 积分。没有搬动位姿、回填速度、按真值触发刹车或从旧轨迹查表输出。旧轨迹只用于 [静态定位标定](pixel_bench.py) 与 [IMU 积分核对](imu_probe.py)，静态定位标定的初值来自带误差的参考位姿，明确排除在动态闭环验收之外。

## 物理与计分

原 FT 等质量 6 V 模型、接触、摩擦、14 轴和轮滑被动轮保持一致。原赛道 7.317875658 m，步行与轮滑均从起点静止姿态起步。保持原躯干基准点横向误差定义，每 5 ms 原样记录一次，包含起步、弯道、换脚、跨线、收步与停车。绝对最大值限 5 mm，RMS 仅作补充。过线同时审计原有 20 ms 判圈时的正向穿越、绕航及完整投影路程。再从该时间块内首次 5 ms 越线样本起算到结束的起点距离，要求半径峰值不超过 5 mm，最后 4 秒每个物理步平面速率均低于 5 mm/s。

直接快速档记录 44,309 / 31,941 个物理样本，分别处理 2,216 / 1,597 张 RGB 原图。重建时，另起原始站姿只复放保存的 14 轴执行参考角，时间和三个空间位置的最大差全部为零，抽存的 25 / 18 张 RGB 图也逐像素相同。见 步行审计（本机 `fast_walk.audit.json`） 和 轮滑审计（本机 `fast_roll.audit.json`）。轮滑为被动轮上的交替推蹬，左右前后轮可出现反向净转和滑移，不能推断为纯滚动。

[queue_bridge.py](queue_bridge.py) 只读调用同工作区 [75 Hz 队列](../actuation/robust/method.md)。视觉惯性估计进入 walkhip2 / mean 策略，按照原 14 轴标称映射取整到 4,096 格，以 15、15、10 ms 周期模拟保持。种子 914，mix6 每笔约 20% 概率延迟 10 ms，其余 5 ms。步行 27,381 笔，平均 6.028 ms，轮滑 23,151 笔，平均 6.032 ms。最大取整误差低于半格。队列只在内存中运行。未测试真实总线、舵机死区、回差、负载漂移和供电限制，未向实际设备发包。
## 完整联合链的开发记录

独立留出协议（本机 `holdout/protocol.json`） 的四个种子与以下开发记录分开。开发组仅用种子 914，各形态一圈。

每张原生 RGB 先经 JPEG 质量 82 压缩、再解码。各轴独立采样零均值高斯噪声，陀螺标准差 0.003 rad/s，加速度 0.02 m/s²，四路头部关节读数 0.0005 rad。图像与惯性融合使用 α=0.60、β=1.30、倾角校正系数 γ=0.65 和倾角先验 0.0018 rad。末端 75 Hz 整数队列单独使用种子 914 + 982021。每个形态都从相同的随机序列开头启动，两个形态之间采用配对设计。

| 形态 | 总时长 s | 物理点 | JPEG 帧 | 14 轴指令包 | 整数范围 | 平均延迟 ms | 最后 4 s 速度峰值 mm/s | 终点半径 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 步行记录（本机 `queue_walkhip2_mix6_914_fusion_jpeg_walk.json`） | 367.56 | 73,513 | 3,676 | 27,567 | 1571–2522 | 6.028 | 1.557 | 2.853 |
| 轮滑记录（本机 `queue_mean_mix6_914_fusion_jpeg_roll.json`） | 297.56 | 59,513 | 2,976 | 22,317 | 1454–2644 | 6.032 | 0.873 | 2.139 |

合计 133,026 个物理采样点，无横向超限，图像均成功匹配。从原终点判定块内第一个 5 ms 正向越线点开始至停车，距起点半径峰值分别为 3.063093 / 2.280100 mm。这里的半径由水平坐标计算，横向偏差由最近赛道中心线计算。只回放 14 轴角度指令，重新仿真的时间和三维位置逐点完全一致，抽存的 41 / 34 张 JPEG 解码图也完全一致。独立审计对整条轨迹逐点搜索，首次真实 5 ms 正向越线为 362.805 / 293.090 s，分别比表中 20 ms 判圈回报早 15 / 10 ms。查看 步行回放（本机 `queue_walkhip2_mix6_914_fusion_jpeg_walk.audit.json`） 和 轮滑回放（本机 `queue_mean_mix6_914_fusion_jpeg_roll.audit.json`）。


作为补充因果检验，[队列传感器测试](test_pixel_queue.py) 让时钟、静态 IMU、头部关节与队列随机序列保持相同，只改变 JPEG 解码后的图像。画面分别来自横向偏移 ±3 mm 的原相机。200 个时隙中，步行 167 个时隙、轮滑 199 个时隙的角度输出发生变化，首帧黑屏时均拒绝运行。该测试不推进真实动力模型，仅说明像素能够影响整数控制输出。见 测试结果（本机 `tests_queue.txt`）。

## 消融和扰动

- 无压缩、理想惯性测量时，初版轮滑 standard 用 α=0.72、β=0.05，第 113.73 秒起超限，全圈峰值 7.270 mm。把位置修正与速度修正降到 α=0.24、β=0.018 后，标准档两形态均合格。快速档仍为 0.72 / 0.05。参数对应 `point += alpha · 图像位置差`、`vimu += beta · 图像位置差`，后者转回惯性坐标。
- 将原始 RGB 经原工程 `arena.jpg` 以质量 82 编码后重新解码。原始颜色门限在首帧失败，改为标定后的亮度分层得到 `jpeg_fit`，单独测试步行 standard / 轮滑 fast 最大 3.400 / 3.808 mm。
- `loss` 每 47 帧将第 18 帧替换为黑帧。步行丢 47 帧、轮滑丢 34 帧，全部在下一帧恢复，两侧最长定位间隔 200 ms。快速档峰值 4.031 / 3.840 mm。连续遮挡从 1.7 s 开始，1.805 s 结束试验，距离最后有效帧 205 ms。启动黑屏时不发出第一组动作。失锁退出不计为停车成功，没有验证实机紧急停车。
- 惯性扰动为每轴独立高斯陀螺噪声 σ=0.003 rad/s、比力 σ=0.02 m/s²，头部编码器 σ=0.0005 rad。种子 914，未模拟系统性偏置。原方案直接加噪后，步行 40.305 s、轮滑 46.205 s 失锁。只加速度及姿态反馈增益的两次试验也有失锁。最终 `fusion3` 联合拟合倾角，使用 α=0.60、β=1.30、倾角校正系数 γ=0.65、倾角先验 0.0018 rad，步行 standard / 轮滑 fast 峰值 3.262 / 3.998 mm。
- 同时启用惯性与关节扰动、JPEG 82 和倾角拟合的 `fusion_jpeg`，快速步行最大 5.214 mm，有 7 个物理步超限。改用标准步行，种子 914 最大 3.858 mm，轮滑 fast 最大 4.282 mm，二者停车半径峰值分别为 2.225 / 3.002 mm。另一次轮滑快速档种子 511 峰值 4.899 mm，余量很小。部分探索命令因并发限额主动提前结束，只保留日志，未纳入完整结果。未完成试验不会被当作达标。

本组分别选择了不同的步态和视觉参数。部分工况为调参时使用，样本不足以推断泛化概率或安全界限。额外的定位延迟、处理器负载、传输丢包、惯性零偏、多种地面和环境光变化尚未覆盖。

## 复现

在本目录下使用原工程 Python 3.12 环境。现有文件为本次记录。同名复测会重建本目录内对应归档，可先将本目录脚本复制到相邻新目录再复测。以下为 PowerShell 示例。

```powershell
$env:PYTHONUTF8 = 1
$env:OPENBLAS_NUM_THREADS = 1
$env:OMP_NUM_THREADS = 1
$py = 'D:/资料/MicroDuck/07_本地仿真/.venv312/Scripts/python.exe'
& $py -B test_pixels.py
& $py -B test_pixel_queue.py
& $py -B -c "from visual_run import simulate; [simulate(f, 'fast',profile='fast',vision_options=dict(alpha=.72,beta=.05)) for f in ('walk','roll')]"
& $py -B -c "from visual_run import simulate; [simulate(f, 'smooth',vision_options=dict(alpha=.24,beta=.018)) for f in ('walk','roll')]"
& $py -B audit_rgb.py fast_walk fast_roll smooth_walk smooth_roll
& $py -B ablation.py walk loss fast
& $py -B ablation.py roll loss fast
& $py -B ablation.py roll persistent fast
& $py -B ablation.py walk black standard
foreach ($case in @('jpeg_fit','fusion3','fusion_jpeg')) {
    & $py -B ablation.py walk $case standard
    & $py -B ablation.py roll $case fast
}
& $py -B queue_bridge.py walk walkhip2 mix6 914
& $py -B queue_bridge.py roll mean mix6 914
& $py -B queue_bridge.py walk walkhip2 mix6 914 fusion_jpeg
& $py -B queue_bridge.py roll mean mix6 914 fusion_jpeg
& $py -B audit_rgb.py queue_walkhip2_mix6_914_walk queue_mean_mix6_914_roll
& $py -B audit_rgb.py queue_walkhip2_mix6_914_fusion_jpeg_walk queue_mean_mix6_914_fusion_jpeg_roll
& $py -B visual_summary.py
& $py -B visual_report.py
& $py -B visual_report.py queue
& $py -B visual_report.py stress
```

联合扰动用 `queue_bridge.exercise` 调用 `ablation.trial`，仅在当前进程内临时替换采样函数并在结束时恢复。并行实验须用独立进程。

接口为 `from visual_run import VisionLap`，用 `VisionLap(bot, profile='fast')` 直接创建，或者 `VisionLap(bot, profile='standard', vision_options={'alpha':.24,'beta':.018})`。队列入口可使用 `from queue_bridge import QueuedVision`，传入原生 FT 对象，并指定 `plan='walkhip2'` 或 `plan='mean'`、`mode='mix6'`、`seed=914` 及相同的 standard 视觉参数。每次调用 `step()` 推进 20 ms，过程中不要另行驱动同一个机器人。`complete` 仅表示过线，继续到 `done` 后查 `success`。

每组 JSON 为标量指标，NPZ 含逐物理步 `trace`、估计器 `input_frame`、逐次视觉匹配结果 `vision`、电机参考角 `target_rad`、每 90 帧抽存的相机图 `rgb` 及 `frame_step`。队列另存每包的发送与执行时隙。运行 [visual_summary.py](visual_summary.py) 可从全部轨迹复核，运行 [audit_rgb.py](audit_rgb.py) 仅复放指定组。脚本全程在本地离线运行。

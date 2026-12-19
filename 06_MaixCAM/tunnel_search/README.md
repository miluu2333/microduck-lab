# MicroDuck｜语音隧道搜寻桌面验收版

此目录不访问电机、串口或 SSH，不改变板上的 APP。任务模拟、姿态物理仿真、真实整机是三个不同层级：任务中的 `advance_one` 目前不是 MuJoCo 的真实落脚事件。仿真轨迹不是腿部里程计。

## 三种运行方式

在此目录执行 `python demo.py --scenario target`：输出新建于 output 下的任务记录、轨迹 CSV/SVG 和目标 PPM 图。`--scenario absent` 验证覆盖完成才报告未找到。`depth_lost`、`depth_replayed`、`blocked`、`bad_marker`、`rgb_transient`、`dark_rgb` 等只算未完成而不是未找到。

`python console.py` 开启无硬件桌面会话。键入“寻找红色标志”，运行中输入“查询状态”或“停止”；`:quit` 会取消。若想输入录音，使用下面的 ASR 环境启动 `console.py --model $m`，在控制台键入 `:wav fixtures/audio/search.wav`。已有任务拒绝第二个寻物；文字停止同时使正在转写的旧启动录音失效。WAV 模式是按键录音后的文件接口，并非已接实机麦克风。

第三种方式：把 `dist/microduck-desk-sim.zip` 和 `dist/SHA256SUMS` 放进空目录，运行 `sha256sum -c SHA256SUMS`，以 Python 3.10+ 解包，进入 `tunnel_search` 执行 `python3 -m unittest -v`。包只含纯 Python 任务逻辑、文本控制台和测试，不含 ASR、运控或硬件驱动。WSL Ubuntu 22.04 已在临时目录验收；这不是 MaixCAM 系统兼容性证明。

**2026-12-11 重新出包**：`console.py`、`desk_session.py`、`search.py` 在旧包之后有改动，旧 `dist` 已过期。用 `python build_sim.py` 从当前源码重建，`dist/SHA256SUMS` 现在为 `5b256240…d12fa`。校验方式（Windows）：`(Get-FileHash dist\microduck-desk-sim.zip -Algorithm SHA256).Hash.ToLower()` 与 `SHA256SUMS` 比对。新包在临时目录解包后：`python -m unittest discover -q` **16 项通过**，`python demo.py --scenario target` 与 `--scenario absent` 都返回 0 并产出 `mission.json`/`route.csv`/`route.svg`/`evidence.ppm`。

## 语音模型和复现

离线 PC 上的 `faster-whisper-small` + 整句白名单是默认路径，未微调 Whisper。另训练了一个对数梅尔特征 + 核岭分类器 `output/acceptance_v1/commands_v1.npz`，只作对照。120 条合成语音：Huihui、Kangkang 两声线 80 条训练，Yaoyao 的 40 条测试（30 已知 + 10 拒识）。测试声线未训练；这一组的句式有重叠。另有 20 条未用于训练的新句式专测误触发。

```powershell
$m=(Get-ChildItem "$HOME/.cache/huggingface/hub/models--Systran--faster-whisper-small/snapshots" -Directory | Select-Object -First 1).FullName
$p='.\.venv-asr\Scripts\python.exe'
$out='output/recheck-'+(Get-Date -Format yyyyMMdd-HHmmss)
# 首次重建合成数据：Windows 安装相应语音后执行 ./synth_commands.ps1 与 ./synth_challenge.ps1
& $p command_bench.py --out $out
& $p command_bench.py --whisper $m --out $out
& $p challenge.py --model $m --out $out
& $p wav_session_check.py --model $m --out $out
```

环境版本见 `requirements-asr-win-lock.txt`。本次 Whisper 模型缓存快照 `536b0662742c02347bc0e980a01041f333bce120`。40 条中的识别时间中位数约 5.38 秒（CPU，包括解码，非板端延时）。**语音取消不能代替独立本地人工急停。**

|路径|标准口令正确|固定负例误放行|额外未见负例误放行|决定|
|---|---:|---:|---:|---|
|训练的小分类器|30/30|0/10|6/20，其中 4 条误派寻物|不允许派单|
|Whisper + 整句白名单|30/30|0/10|0/20|仅启用桌面模拟|

以上不是多人真声、回声、噪声或口音评测。`output/acceptance_v1/{kernel,whisper,challenge,wav_session}.json` 可逐条审计。三段 WAV 测试在同一任务运行中查询并取消，步数依机器推理耗时而变，不是制动距离。`output/acceptance_v1/linux-smoke.txt` 为独立解包测试结果。

## 运控与上板边界

`../../07_本地仿真/maixcam_training/` 保留原 PPO 权重；新脚本 `resume_turnrate.sh` 从 guided_239 续训，独立记录到 `turnrate_runs/`。`eval_junction.py` 将航向真值用于 90° 闭环，仅作模拟。不把新检查点自动安装到机器人。

后续上板顺序：授权 SSH 后先只读盘点系统/架构/空间和 Python 版本；备份现场应用；先在独立目录验证静态输入与日志；再验证躯干 IMU、方向、反馈、失联和人工停机；由现场监护人确认运动测试条件后才给运动输出。部署失败不替换启动程序。场地实验不进入真实矿井。

## 本轮运控决策（2026-12-10，模拟）

从第 239 轮检查点续训 32 轮并导出第 270 轮 ONNX。独立 90° 左右转测试：原模型 23/24，新模型 22/24；新模型在长右转时综合门槛仅 5/12。保留原策略，新模型不进入默认配置。配对评测、ONNX 导出误差、逐试次结果及决定见 `../../07_本地仿真/maixcam_training/turnrate_runs/20261210-023420/`。两策略都未达到 90° 测试全部通过的条件。

验收页：`output/acceptance_v1/index.html`。纯任务层全场景复跑：`python scenarios_check.py --out output/new_scenarios`（输出目录须不存在）。下一步优先消除右转漂移、把转向和落脚反馈连接到任务模拟，另用真人语料检验语音。完成这两项前不申请真机行走。

## 第二轮：任务接入 CPU MuJoCo（混合仿真）

`physical_body.py` 加载本项目的装配 XML、guided_239 姿态策略和 track0_34 步态策略。`physical_field.py` 用机身位置/航向真值以及脚底与地面接触控制前进。收到足端连续离地、重新稳定触地、与上次确认脚交替且有正向位移的证据才记一步；不是固定加坐标。真值检查点、RGB/深度夹具及 XML 位置执行器不等于实机传感器、BAM 或经过标定的里程计。物理回放仍是开阔平面，未模拟撞墙。

在此目录执行（输出须为新目录）：

```powershell
python physical_check.py --out output/physics-new
python physical_field.py --scenario target --out output/replay-new
python physical_render.py output/replay-new
# 本项目本机默认 Python 有 opencv，负责渲染；语音与物理联合环境见 requirements-physics-asr-win-lock.txt
& $p wav_session_check.py --physics --model $m --out output/speech-physics-new
& $p console.py --backend physics --model $m
```

其中 `$p` 和 `$m` 与上方 ASR 命令一致。八场景结果 `output/physical_v1/matrix1/matrix.json`；目标案例 105 次落脚，34.38 s 仿真时间，结点顺序 J1→A→J1→B；无目标 151 步才报告已查范围未找到。初版未限制路径末端，错过 J1 后走满步数预算，保留于 `output/physical_v1/first`；现版按有限路段修正航向，另设越站拒绝。完整回放 `output/physical_v1/visual/simulation.mp4`（430 帧）。三段合成 WAV 驱动同一物理任务及取消结果见 `output/physical_v1/speech1/wav_session.json` 和对应 ID 的 `mission.json`。此软件尚未获准控制实机，也没有验收黑暗隧道自主定位或完整麦克风链路。

## 第三轮：渲染图像与深度进任务循环

从本目录执行 `python sensor_check.py --out output/sensor-recheck`，然后 `python sensor_report.py output/sensor-recheck`。需要本机带 ArUco 的 OpenCV、MuJoCo、NumPy 和 ONNX Runtime。原始图像、停机深度数组、逐帧/逐步判定均在输出目录。六案例固定场地，非统计成功率；验收页 `output/sensors_v1/gate2/index.html`。

在模拟 T 形通道，出口由四向深度估计，足前用倾斜深度相机复核地面，天花板标签由 ArUco 解码，红标从带深度距离约束的 RGB 画面复核。用黑场、无目标、挪到另一支路、遮标签及加墙作独立对照。原地板渲染范围不足（pilot 第 19 步返回 unknown），扩大可视范围而未放宽地面检查。无目标回到起点曾因读牌失败安全退出；相同原图双尺度解码后正确读出 S。

**尚未消除的假设**：相机是隐去自遮挡、按全局方位稳定的理想观察架，无机械扫头延时。低层仍知道路段端点和机器人真值位置。地面相机门控不覆盖转身全过程或真实制动距离。任务做已知范围覆盖，不能据此宣称能自主探索未知暗隧道。真机相机位置、畸变、光源与 ToF 标定也未验证。

## 第四轮：无路段坐标导航分支

`local_field.py` 用陀螺积分维持相对航向，按两侧墙距居中，并在读到新编号后用标签像素偏差确定是否到站。无需读取新的路段长度或目标世界坐标。真值用于生成相机图像、底层稳定检查和审计轨迹；没有实现完全无真值的机器人。角度由已知初始朝向起算；四向观测仍是理想可转动、稳像且去掉自身遮挡的相机架，不代表实际镜头能覆盖这些视角。物理真值接触不等于已装足底传感器。

`python local_check.py --out output/local-recheck` 后运行 `python local_report.py output/local-recheck`。本轮固定九场景的现场记录：`output/local_nav/matrix2/index.html`。变长场景两支路分别 +0.22 m / −0.14 m，不改变跟随器配置；中途发现时记录最后确认的 J1、行进/观测方向和两帧照片，不冒充已到 B。变长无目标测试独立要求全覆盖返回 S。保留 `pilot` 和 `servo` 的失败结果，不将同一确定性地图重复运行当作统计成功率。

## 第五轮：带安装位置和关节限位的头部试验

- `python mount_bench.py --out output/new-static` 固定机身，比较装配 XML 原相机外参与假设的前向外参。保留视觉网格、自遮挡与默认 45° 垂直视场。`head_camera` 的零位视轴在原 XML 是 −X；前向外参只在内存中试验，不改原模型。静态插值时间不是舵机响应时间。
- `python mount_check.py --out output/new-dynamic` 使用 MuJoCo 动力学，站定策略控制腿，限幅位置回路控制头部四关节；退出码 2 表示未获准升级。证据 `output/head_v1/decision1/index.html` 与同目录 JSON、PNG。抬头用两关节组合 50°/−55°；近站判断需要角度、图中面积与中心偏差合格。远牌不能当本站。低头深度为同轴理想仿真深度，不是独立 ToF 接口。
- 四个固定场景的前向、读牌与地面门槛通过；侧扫因机身累计漂移超过 8 cm 而拒绝，当次图像仅供诊断。未替换旧导航后端，也不支持直接上板运动。下一步需要验证小角度扫头与机身转向组合，或训练同时跟踪头姿与限制平移的姿态策略。

## 第六轮：自由机身、连续七视角的驻站验收

`python station_check.py --out output/new-station` 运行六种固定条件；`python station_check.py --holdout --out output/new-holdout` 测反向初始偏移与额外黑场。两条命令都要求新目录；退出码 2 表示本组至少一项失败。查看 `output/stance_v1/gate2/index.html` 与 `output/stance_v1/holdout1/index.html`。首轮偏移 S 漏检留在 `gate1`，静态关节补偿与未降低参考站高的失败结果留在 `pilot`、`ik1`。

在独立模型状态中用足端约束和重心求腿部参考，将参考站高降低 10 mm；物理机身仍自由，头部四关节与腿部由原 XML 执行器驱动。固定抬头角为 40°/−43°。用同一相机原图按 2、1、0.5 倍检测，只有单一一致编号且满足原几何阈值才算近站读牌。全程保留 8 cm 最大水平漂移、机身向上分量 ≥0.90 与双脚接触等门槛。黑场保留理想深度；不能据此推断真机夜间深度性能。

这是从预置站姿开始的模拟驻站试验；未验证行走到站后的切换、可通行支路辨识或实机相机外参。后续首先在同一物理状态中完成“行走→驻站→取像→再起步”，不瞬移、重置或把站点坐标当作识别结果。

## 第七轮：连续短程到站与再起步

`python handoff_matrix.py --out output/new-handoff`（使用不存在的新目录）。本轮验收页 `output/handoff_v1/matrix2/index.html`，五个场景的逐项结果在 `matrix.json`。每个案例包含 `result.json`、按 50 Hz 记录的 `trajectory.npz` 和相机图片。`pilot`、`settle1` 保留错过停车窗口后的失稳轨迹；`matrix1/nearer`、`retry1` 保留有牌但未能确认的现场。

S 前短距起步，理想上视相机给出像素偏差和刹车触发。头部相机必须独立确认相同近站编号；侧扫回中后重新低头，使用起步前的新深度帧。复用同一 MjData、策略历史、关节和速度，中途不复位。成功场景在 80 个行走控制周期后再刹车，验证前向位移、交替落脚和末端站稳。熄灯对照在刹车后注入，未确认编号时保持不出发。驻站相机加了 0.35 倍读码，设定不影响上视停车相机。63 张上一轮图像的近站判断与原记录一致。

限制：模拟上视相机和航向真值仍参与接近阶段；仅 S 站、短程、固定仿真地面。起步前有深度门控，后续 80 周期不是连续避障。该测试不是整条路线验收，不能授权板端运动。下一步替换接近阶段的上视触发，验收行走中的头部取像、丢牌停车和遮挡对照。

## 第八轮：只用头部相机触发短距停车（未通过 8 cm 到站验收）

`python gaze_matrix.py --out output/new-mounted-approach`。查看 `output/gaze_v1/gate1/index.html`、`decision.json` 和每个场景的带时间戳轨迹。**当前预期总门槛退出码为 2**，因为程序分别检查光学判定与停稳后机身是否距 S 中心不超过 8 cm。正常和偏移起点光学判定通过，中心误差分别 19.07 cm、18.78 cm。不可用“近站读码”代替到站。本分支未并入任务导航，不会读到标签就放行再起步。

行走控制用真实参与动力学的模拟头部相机、假设的前向外参、已知标记边长 16.2 cm、相机内参及多尺度角点。由 PnP 估计相机到标记中心在标记平面上的投影距离；两次连续小于 17.5 cm 才发出接近停车请求。这不是机身中心到站的直接测量。相机像素横偏控制转向；策略内部仍使用模拟 IMU/姿态，稳定与停机审计仍使用仿真真值。读牌阶段不检查前方连续通行情况。

对照：熄灯、只隐藏 S 标签而保留环境照明，都在行走第 12 个控制周期后注入；从注入到发出停车指令为 0.10 s，其后 0.62 s 通过双脚和速度稳停门槛。起点全黑时未发出行走命令。不能据此推断任意丢牌时刻都能稳停：`output/gaze_v1/brake1`、`control/{0,1,2}` 均记录了晚刹车丢牌失稳。`gaze_probe.py` 用于复跑固定角的失败基线。下一步优先做抬头行走的受控减速/回正与跨步态相位停稳评测，而非继续放宽距离或视觉阈值。

## 第九轮：不同步态时刻的停车比较（仿真）

`python brake_phase.py --out output/new-phase` 复跑同状态配对实验；`python brake_phase.py --out output/new-phase-holdout --phases 9 15 21 28 33 36 39 42 43 45 --modes baseline zero20 ramp16 --start -.235 --y .01` 复跑偏移起点。每个分支复制 MjData 和策略上次动作，不向原轨迹写回。zero20 从刹车当拍起要求零速，沿用行走策略 20 拍后切到站姿。模拟按 50 Hz 采样，双脚和速度门槛持续 6 拍，之后再检查一秒的位移（最多 2 cm）及窗口末尾的稳定性，整个刹车窗口位移不超过 8 cm。不是实机失电制动，也不是一秒内每一拍速度都满足稳态阈值。

首组 baseline 4/7、zero20 6/7；偏移起点 baseline 4/10、zero20 8/10，后者剩余两个样本最大位移为 8.42、10.32 cm。完整记录在 `output/brake_v1/{training,holdout}/results.json`。集成视觉对照 `python brake_visual_check.py --out output/new-brake-visual`，或对已有输出 `python brake_visual_check.py --out output/brake_v1/visual --audit-existing`。五案例停车结果与预期相符，两明场到站中心误差 12.95/11.62 cm，故整体退出码为 2。故障用例只验拒绝及稳停，不以其位置计入到站。该停车方式未设为默认，不能据此授权上板。

## 第十轮：头部相机引导的驻站微调（实验分支）

运行 `python adjust_check.py --out output/new-adjust`，输出目录不能已存在。证据 `output/adjust_v1/gate2/matrix.json`；当前整体退出码应为 2，不应升级为默认导航。每个案例的 `trajectory.npz` 保留每拍机身与关节轨迹，`look*/views.json` 和对应 PNG 可查每次重拍。初次刹停后的有限前移必须有正确的近站标签和清晰的地面深度；最多两次短移。地面缺失对照在深度判定接口注入 unknown，并非物理 ToF 故障测试。

由已知尺寸标签的 PnP、模拟关节角、假设的前向外参和机身重力方向估计机身中心相对标签的水平偏差。不用 S 的世界坐标做修正决策。靠近后两次新图测距均需 ≤6.5 cm，两次之间保持姿态至少 50 个控制周期；独立检查这段轨迹始终在 S 的 8 cm 范围内。两个起点通过，终态误差 6.29 / 5.68 cm；第三个明场起点不能完整复认，停在 13.99 cm 且未发出修正行走指令。遮牌、深度未知两例均未前移。`pilot` 和 `gate1` 保留失败对照。微调脉冲期间没有连续复查地面或跟踪标签，不能用于实机。下一步用画面中可见牌边界引导重新取景，边界只可引导镜头，不能代替完整解码或授权行走。

## 第十一轮：牌边缘只引导镜头；到站按连续窗口复核

`python adjust_check.py --out output/new-edge` 和 `python adjust_check.py --holdout --out output/new-edge-holdout` 分别运行主矩阵、冻结参数的新起点及空白牌对照。当前两组都有未通过的明场场景，预期退出码均为 2。查看 `output/edge_v1/index.html`（构建命令 `python edge_report.py output/edge_v1`）。`edge_gaze.py` 只从亮边框连通区生成有上限的转头和俯仰修正；最多四次补拍，不返回编号、站点或行走许可。完整读牌与地面门控没有放宽。到站复核以 0.2 秒间隔采样，至少六次完整同码且各次测距均不超过 6.5 cm，覆盖至少一秒；任一不合格样本清空窗口，达到 20 次检查预算则拒绝。8 cm 轨迹审计仍独立。

第三个原失败点从无修正（13.99 cm）变为读牌后短移一次（最终 6.45 cm），仍未通过一秒视觉复核；不能报告成功。两个既有起点仍通过。独立起点一个在接近阶段丢牌、一个到 5.77 cm 但未确认，空白牌不触发前移。不可将几个固定起点当作总体成功率；不接入默认导航。后续区分确认窗失败是掉码还是测距越界，验证跨起点的取景反馈与测量稳定性。

## 第十二轮：区分丢码与临界测距（水平顶牌假设）

复跑：`python adjust_check.py --out output/new-verify-main`；`python adjust_check.py --holdout --out output/new-verify-contrasts`。本次主矩阵通过，对照组因 `unseen_left` 在接近阶段丢牌而退出 2。这些案例已用于排查，不是泛化成功率。证据 `output/verify_v1/{main,contrasts}/matrix.json`、窗口独立复核 `output/verify_v1/audit.json` 与各案例的 `adjust.json`、原图、`trajectory.npz`。

旧 `different` 的 19 张复核帧全部解出 S，却在 6.5 cm 附近波动；旧 `unseen_right` 仅 1/19 张复核帧解出 S。驻站确认时保留完整解码与 PnP 质量检查，利用已知水平牌面和模拟重力方向，将角点射线投至同一平面，按四边及对角线的已知长度拟合距离。若几何不一致，拒绝估计。若丢码，只重调视角，旧合格窗口作废，不盲走。每次复核写入 verify_sample 与拒绝原因。6.5 cm 视觉阈值、至少 1 秒持续时间和 8 cm 独立轨迹阈值不变。此模型不适用于任意倾斜顶牌或未标定相机/IMU；没有实机验证。新分支只用于驻站复核，没有改动接近阶段的失牌停车。下一步验证首次丢牌停车后能否先重新取景并安全重新获取编号，而非按历史编号恢复前进。

## 第十三轮：接近中丢牌后的原地重新识别（仿真）

运行 `python recover_check.py --out output/new-reacquire`。结果 `output/reacq_v1/gate1/matrix.json`；自然丢牌案例的 `recover/events.json` 记录新取像、编号与方位、地面检查、短移与停车。恢复仅在零速过渡已通过稳定门槛后显式启用，原默认分支仍拒绝继续。一对停车后、相隔至少 10 拍的新图需同时读出同一编号，水平位置差小于 1.5 cm；低头重新检查脚前深度，缺失则不走。一次有界 18 拍前移，随后 20 拍零速过渡。这个短移没有连续地面复核，不代表实机安全性。

固定失败起点的恢复判定通过，但短移后未再次确认 S，最终距中心 19.82 cm，所以总验收预期退出码为 2。持续遮牌、熄灯、恢复时深度 unknown 三种对照均未在首次停稳后启用行走策略；深度 unknown 是判定接口注入。24、30、36 拍对照均未到站，36 拍还未通过刹车位移门槛。保留 `output/reacq_v1/sweep`。下轮需要测量取牌至低头期间的机身航向变化，再检验以最新方位控制短移的效果，不将加长开环前移当作修复。

## 第十四轮：恢复短移时用陀螺仪逐拍纠偏

`python steering_check.py --out output/new-steering`（新目录）。验收页 `output/steer_v1/index.html`，固定开环与反馈的配对观测 `output/steer_v1/paired/compare.json`。基线读牌至低头阶段航向仅变 −0.91°，机身向后移约 3 cm；开环的主要偏转发生在 18 拍行走中（−28.11°）。新实验不延长短移，利用逐拍平均模拟机身角速度，自读牌起积分相对姿态，再按视觉目标方位与累计相对航向的差调节转向。小角度仿真近似，不是完整带偏置估计的航姿系统。闭环没有补偿平移。反馈仅通过显式参数启用。

五个固定 S 起点在同一入口通过；每例窗口内至少六张合格图、至少一秒且真实轨迹未超过 8 cm。自然丢牌恢复案例终态 5.10 cm；熄灯、持续遮牌、深度未知停稳后均未再次发出行走命令。未检验 J1/A/B 站、多站连续搜寻、真实传感器误差或上板，不能以此声明整机完成。下一轮优先把同一驻站逻辑扩展到 J1 站的不同接近方位，验证编号冲突不放行。

## 第十五轮：J1 岔口三向近站与编号冲突

复跑命令（输出目录须为新目录）：`python junction_station.py --out output/new-j1`；`python junction_conflict.py --out output/new-j1-swap`。前者从距 J1 中心 23 cm 的三个预置位置出发，分别沿 S、A、B 通道方向接近，控制参数使用 S 站配置，世界坐标仅用于摆放与验收。三次最终误差分别为 6.37、6.20、6.43 cm，确认窗口内最大值分别为 6.39、6.22、6.46 cm。任务期望 A 而实际读到 J1 时，零行走指令退出。后者先正确锁定 J1，再把渲染牌面换成 A；第 110 拍注入，第 111 拍读到新编号并请求刹车，通过 zero20 稳停门槛，未重新派发运动。换牌不是物理移动机器人。这些结果不等于验证了从各站走完整条路或已通过岔口选路。

证据：`output/junction_v1/gate1/matrix.json`、各场景轨迹与相机图片，及 `output/junction_v1/moving_swap/decision.json` 和 `brake.json`。下一阶段需要把近站采样和路线搜索接在同一段连续物理状态上，而非从 J1 附近初始化。

## 第十六轮：从 S 到 J1 的连续物理轨迹

依次运行 `python continuous_leg.py --brake baseline --out output/new-leg-clear`、`python continuous_leg.py --brake baseline --barrier --out output/new-leg-blocked`，再运行 `python continuous_audit.py output/new-leg-clear output/new-leg-blocked --out output/new-leg-audit.json`。该近站和通道混合分支全程使用同一个机身动力学状态、策略历史和 50 Hz 时钟。S、J1 头部取像独立确认；通道中墙距、脚前深度及触发停车的上视读牌仍来自理想相机架，不是真机全头部控制。路线固定为 N；未测试岔口选路或返程。

畅通：24 次交替确认落脚，J1 最终误差 3.526 cm；障碍：9 次确认落脚后停止，不执行 J1 验收。直接切至站姿的刹车最大位移为 4.08/3.33 cm。先前 20 拍零速再转站姿在这两个状态中超过 8 cm 限值，记录保留于 clear1、block1。其他相位的试验不因此被推翻。本轮独立审核见 `output/continuous_v1/acceptance.json`，完整的事件、轨迹、读牌图片在 `output/continuous_v1/paired/baseline_{clear,blocked}`。

## 第十七轮：在岔口停车，再由头部相机确认 J1

复跑三场景：`python opening_check.py --out output/new-opening`（使用新目录）。仅复核已保存数据：`python opening_check.py --audit-only --out output/mounted_trigger_v1/four`。审核程序独立重读确认窗口的 PNG、比对步序、复算逐拍刹车位移和窗口位置误差。原来的连续行走基线仍可按第十六轮复跑。

新分支禁止理想架取 RGB 或上视图；侧向深度连续四次落脚采样同时满足 0.9 m < 左右墙距 < 4 m 才请求停车查牌，脚前深度不是 clear 则优先停。原三次阈值试跑已存 `output/mounted_trigger_v1/pilot`，虽停稳却未找到 J1；四次阈值仅在此固定 T 形场地测试，不是通用岔口参数。畅通：24 步，J1 确认窗 6 张/1 秒，最大误差 4.237 cm。障碍：9 步，刹车峰值 3.332 cm，不启动 J1 检查。遮去 J1：24 步，刹车后无行走，抬头未确认编号，拒绝到站。独立验收 `output/mounted_trigger_v1/four/acceptance.json`。

剩余限制：两侧墙距和行走中脚前深度仍由理想架生成；没有完成头部传感自主通行或实机验证。下一项先把已保存两种通道轨迹逐步用实际安装位姿的仿真镜头回放，观察脚前深度是否可用以及障碍最早可见时机，再决定是否替换在线传感。

## 第十八轮：脚前深度回放、低头角度与逐拍行走保护（仅仿真）

依次运行（输出目录须为新目录）：

```
python footprint_replay.py --input output/mounted_trigger_v1/four --out output/new-foot-replay
python footprint_gaze.py --input output/mounted_trigger_v1/four --out output/new-foot-gaze
python footprint_walk.py --out output/new-foot-walk
```

落脚区以水平机身轴为基准，前方 7–25 cm、宽 34 cm，12 格都见到地面才 clear；深度点投影使用准确的仿真相机位姿和地面高度，不是已经解决了实机标定。普通行走的畅通轨迹上 0/24 次看到完整地面；障碍在第 1 步入镜，第 8 步落入保护区（碰撞几何间距 24.596 cm）。原系统第 9 步刹车，刹车期间最近间距 15.53 cm；不是第 8 步实际制动数据。固定机身、直接设置关节的可见性对照：20 组角度在 5 个姿态选择，颈 20°、头 75° 在同轨迹另外 19 个姿态全部看全。不能以姿态回放代替动态控制。

独立自由机身试验由关节控制器缓慢低头（站姿转行走），每一拍先验地面后允许行走。未接航向控制。畅通中前进到 x=0.478 m 时偏航 47°，侧墙进入保护区而停车；横向不是误检。障碍场景在 x=0.339 m 停止派发行走；标签事后核对触发来自 barrier。第四拍行走后注入 unknown，未再派发行走。三者均通过原站姿刹车门槛，峰值 6.58/4.73/0.74 cm。没有接入默认 S→J1 流程。固定证据：`output/footprint_v1/{replay1,gaze1}/report.json`、`output/footprint_v1/walk1/trigger_audit.json` 与各场景轨迹。下一轮：对照同一低头步态加入陀螺仪航向纠偏，不能为了过关去掉 unknown 或侧墙保护。

## 第十九轮：低头步态的 IMU 航向纠偏与停车距离

复跑：`python footprint_walk.py --feedback --compare --out output/new-heading-pair` 对照同一物理状态与策略历史的六种站姿刹车；`python footprint_heading_check.py --speed .12 --out output/new-heading-gate` 复跑四个停车时刻和两个故障对照。独立复核既有记录：`python footprint_heading_check.py --audit-only --out output/footprint_heading_v1/speed12`。

相对启动姿态积分三轴陀螺仪，偏航误差与机身角速度反馈生成有界转向指令。速度指令 .15 时，第 126 拍行走完成后的真实偏航由无反馈 47.02° 降至 8.56°，但走满 150 拍后的制动峰值 8.17 cm 不达标；五种回正头部的速度均未改善该时刻的结果。没有更改 8 cm 门槛。

速度指令降至 .12 后，畅通轨迹在 146/150/154/158 拍分别停车，实测刹车峰值 4.289/5.176/4.123/4.035 cm；障碍停车 4.876 cm；第 4 拍后深度未知停车 0.719 cm。审核比对每个 walk 的前置 clear 与足迹格数、制动期间实际轨迹与动作序列、时钟、原有停稳条件。见 `output/footprint_heading_v1/speed12/audit.json`。四个停车时刻来自同一路线、同一初始状态，不是四条独立路线。这是无重置的短程试验，不含 S/J1 的认站、通道居中或硬件误差；尚未替换实际路线的传感器。

## 第二十轮：头部逐拍验地面，连续完成 S → J1（固定 T 形场地）

复跑四场景：`python footprint_leg_check.py --out output/new-footprint-leg`。仅重新渲染、解码和核查既有轨迹：`python footprint_leg_check.py --audit-only --out output/footprint_leg_v1/two`。

S 站确认、低头、步速指令 .12 的通道行走、停车与 J1 复核共享同一 MuJoCo 状态和策略历史；通道内每个 20 ms 行走指令前用头部相机获取深度、检验机身前方 12 格，不重用上一拍的通行判定。横向深度每 4 拍采一次，仍来自理想相机架，用于墙距纠偏与岔口提示。先前 48 拍的连续宽阈值在侧距波动时错过岔口，最终脚前报阻，未报到站（`output/footprint_leg_v1/pilot`）。两次相邻采样双侧均超过 .9 m 时只停车查牌，不据此判断站号。宽阈值仍依赖固定场地。站点扫描仍使用既有控制器，并非实机输入链路。

`output/footprint_leg_v1/two/acceptance.json`：畅通，276 拍行走，19.38 s 完成，J1 确认窗 6 张/1 秒、实际最大位置误差 6.04 cm，刹车峰值 2.843 cm。横挡，95 拍后制动，峰值 4.418 cm；注入深度未知，4 拍后制动，峰值 0.828 cm；遮去 J1，276 拍后停稳但驻站读牌失败，未再行走。验收重渲染头部足迹结果、重读成功窗口的 PNG、核对连续时钟及制动轨迹；没有将注入 unknown 当成真实光学深度丢失。下一步验证用头部观测代替理想侧距，以及连续岔口选路与返程。尚未完成硬件误差校准、实机或整项验收。

## 第二十一轮：头部侧距与首次中途停车扫视

`python side_scan.py --input output/footprint_leg_v1/two/clear --out output/new-side-scan`：低头行走原轨迹 70 个侧距采样时刻，左右水平带均不可测。在预置直道、横向偏置 8 cm 和岔口位置，实际策略驱动的停车扫视均取得两侧距离，再低头均可看到 12 格；每次耗时 15.36 仿真秒，机身最大漂移 2.062 cm。使用理想深度、精确仿真外参；不据此推断实机精度。

`python footprint_leg.py --case clear --scan-stride 80 --recheck --out output/new-side-leg`：此实验分支不实例化理想侧距架。第一次走完 80 拍后制动，峰值 3.30 cm；头部取得左右 0.381/0.335 m。实际停车状态下转回低头位不能重新起步：218 次原地复看，175 次见到 11 格，43 次见到 10 格，均未见全 12 格，超时停稳。无障碍与横挡对照在接近横挡前即止步，不能计为路线通过或检出横挡。深度未知注入对照仍在 4 拍后停车。单帧俯仰与小幅横滚、偏航离线搜索在三个保存姿态上均未得到共用的合格角度。参见 `output/side_scan_v1/bench/report.json`、`output/side_scan_v1/recheck/audit.json` 与 `output/side_scan_v1/rollgrid/grid.json`；前一轮路线未替换为此实验分支。下一步逐格定位盲区，再验证有时间与位姿约束的多视角覆盖或姿态修正，维持原停车条件。

## 第二十二轮：保持停车后的站高，恢复扫视后的通道行走

诊断：`python side_gap_check.py --input output/side_scan_v1/recheck/clear --out output/new-side-gap`。原 218 帧的前方最近一排右端格全部缺失；全像素深度与无障碍理论地面投影也不能覆盖该格。半采样另有 43 帧同时缺近排左端。扩大俯仰网格的 252 对设定未找到三个固定姿态均完整的单帧角度。原来扫视后创建的新站姿控制器再次把高度目标相对当前下调 10 mm；对照实验只将此次下调改为 0，不改扫视、12 格、三帧复看、运动速度或刹车门槛。

复跑：对 `clear`、`barrier`、`dropout`、`hidden` 各运行 `python footprint_leg.py --case CASE --scan-stride 80 --recheck --resume-lower-mm 0 --out output/new-side-leg/CASE`（将两处 CASE 替换）。最后 `python side_leg_audit.py output/new-side-leg`。本次证据为 `output/side_gap_v1/holdheight/acceptance.json`。此分支没有实例化理想侧距架；虚拟头部深度、姿态外参、地面高度和固定出发方向仍属仿真假设。通道验地面和终点驻站微调是不同阶段。旧分支默认参数保持不变。

## 第二十三轮：连续 J1 选路、转向、逐拍起步试验

`python branch_turn.py --out output/new-branch/clear`；两个对照分别加 `--fault unknown_side`、`--fault floor_dropout`，使用 `output/new-branch/unknown_side` 与 `output/new-branch/floor_dropout`。三次都从 S 正常走到 J1，不重放关节姿态作为起点。运行 `python branch_audit.py output/new-branch` 重新审核。证据 `output/branch_turn_v1/compass/audit.json`。

旧试跑 `output/branch_turn_v1/live` 将 J1 到站姿态当作航向零点，离站时触发航向保护；新试验自 S 开始积分陀螺仪，收紧转向停止误差。在本场地的已知进站方向下，重新测得左 0.731 m / 右 1.054 m，选择右方，停止转向时绝对航向 -89.36°。确认脚前地面后 12 拍短程指令，沿分支方向净位移仅 0.767 cm。两项数据缺失对照在 J1 后均无行走。此结果不证明整段分支通行、终点到站或完整搜索；下一步用实际分支进度、横向偏差与障碍制动验收，而不是累计命令数。

## 第二十四轮：右分支实走距离与低矮横挡制动（仿真）

从 S 重跑，保留 J1 转向与头部深度保护，不预置机器人到分支：

```
python branch_turn.py --out output/new-distance/clear --horizon 140 --yaw-gain 6 --lead-deg 5
python branch_turn.py --out output/new-distance/barrier --horizon 140 --yaw-gain 6 --lead-deg 5 --branch-barrier
python branch_distance_check.py output/new-distance
```

预设畅通门槛：净进度至少 25 cm，相对分支起步线最大横偏不超过 10 cm；制动轨迹峰值不超过 8 cm。横挡必须在回放深度保护区中有真实横挡像素贡献，且轨迹采样的碰撞几何最小间隙为正。世界坐标、分割标签只用于事后评分，不决定离站方向或放行。基线和只加大增益的对照分别在 1.694 / 4.352 cm 处触发航向保护；采用转向停止点预补偿 5°、行走仍瞄准 -90° 后，畅通组 140 拍净前进 54.415 cm，最大横偏 9.076 cm，制动 2.742 cm；横挡组 54 拍净前进 13.271 cm，制动 3.794 cm，50 Hz 轨迹采样最小间隙 22.779 cm，触发帧有 19 个横挡采样点。`output/branch_distance_v1/{base,gain6,lead5}/audit.json` 分别保留三个对照。本轮尚未验证到达 B、返程、不同入弯方向或实物场景；固定初始条件下调得的补偿不作为整机默认值。

## 第二十五轮：分支中途三向扫视与第二段居中对照

从 S 连续走到 J1、右转并走完原 140 拍短程后停稳，头部扫视左右与前方。用两侧距离差生成有界航向修正；前距未知、左右读数无效、前方太近则不启动第二段。坐标只用于审核。此处“居中”是停车测一次后执行有界修正，不是已实现全程连续居中。

复跑：运行 python branch_center.py --out output/new-center/steer；用 --no-steer 和 --dropout 分别输出到同级 straight 和 dropout；最后运行 python branch_center_check.py output/new-center。原始审核见 output/branch_center_v1/pair/audit.json。第二段居中/直行的净前进分别为 24.569/17.904 cm，停稳时距中心线 18.621/23.432 cm；前距缺失后新增行走 0 拍。未确认 B 站、未检测目标或返程。

## 第二十六轮：连续分支巡航、端墙触发与 B 站视觉诊断

`python branch_patrol.py --out output/new-patrol` 重跑原短段预算；加 `--fault second_scan_unknown` 复跑失效保护。`python branch_patrol.py --startup --out output/new-startup` 同时加入有界起步预算及按剩余前距缩短纠偏前视距离。每组从 S 起步，六段为上限；侧距/前距决定运动，世界坐标仅用于事后评分。基线末段反复在约 51 cm 前距处起停；新版进入 B 查牌流程，但未通过既有驻站几何门槛，预期退出码为 2。单幅斜上图能读 B 不等于到站确认。证据 `output/branch_patrol_v1/startup/clear/diagnosis.json` 与 `branch/B/look0`。两项修改是组合对照，未单独消融；未完成 B 站、目标识别、返程或实机验收。

B 站失败阶段复核：look0 的 up_diagonal.png 确实解码并定位到 B，最大重投影误差 0.348 px（上限 2 px），估计水平距离 8.18 cm，未进入 6.5 cm 确认窗。随后地面检查 clear，9 拍微调、zero20 停稳；look1 的所有复查视角均未读出站牌，最终返回 adjust_marker_missing。因此并非首次定位失败，亦未通过 B 站。使用 python endpoint_reframe.py output/branch_patrol_v1/startup/clear output/new-b-reframe 进行固定停车姿态的离线重取景搜索；这不是物理执行或确认窗口。

## B 站：把读牌位置更新到迈步时刻（2026-12-10，纯仿真）

启用 `--support-odom` 后，只在双脚持续接触地面时，用关节正运动学、模拟基座姿态和足端相对位移更新读牌向量；失去支撑或双足单拍位移估计相差超过 1 mm 则废弃估计。不改默认策略，也不凭里程计确认到站。两脚同步打滑未必能被该方法发现。测试使用模拟接触和姿态，不代表实机里程精度。

在本目录复跑（输出目录须为新目录）：

```powershell
python branch_patrol.py --startup --reframe --support-odom --out output/new-odom/clear
python branch_patrol.py --startup --reframe --support-odom --fault hide_plate --out output/new-odom/hidden
python station_odom_audit.py output/new-odom
python -m unittest discover -q
```

正常组退出码 2 表示 B 到站未通过，不是执行器崩溃。在首次起步决策时，旧向量误差 3.601 cm，实时更新后为 0.064 cm。18 拍微调后制动，重新读到 B，但没有通过 6.5 cm、至少 6 次且跨度至少 1 秒的确认窗；末次向下看得到 blocked，终止时距 B 中心 6.913 cm。用保存姿态重渲染该帧，92 个触发像素来自端墙 wall7。遮牌组无微调、无到站。见 `output/station_odom_v1/audit.json` 与 `clear/blocked_replay.json`（在同一结果目录下）。下一项对照宜限定首次微调的位移或分步复看，而非缩短深度保护距离。

### B 站短步和减少扫视对照

`--station-pulse` 仅限制 B 站微调每段拍数，默认 20；`--lean-recheck` 仅在微调后省去不参与到站或迈步判定的前视，仍须向上读牌、向下验地面（已通过连续视觉确认则无需再迈步）。短步组与深度丢失负例见 `output/station_pulse_v1/audit.json`。加 `--lean-recheck` 的 15/20 拍结果见 `output/station_lean_v1/audit.json`：15 拍仍达上限，20 拍仍被端墙拦截。不将这些选项设为默认，不缩短深度保护距离。下一步优先做有界横向对准和制动位移建模，而不是继续调短步拍数。

桌面独立包、离线语音、板端发布包静态核对和分阶段上板顺序，统一见 [无硬件验收与上板清单](无硬件验收与上板清单.md)。

### 连续返程 B → J1（桌面 MuJoCo；固定场景）

在本目录运行 `python run_return_matrix.py output/new-return-matrix`。三组均从 S 起步，经 J1 到 B，读到 B 并找到红色目标后才离站。正常组要求返回 J1 并通过独立回放；遮住返程 J1 站牌时不得穿过未确认的岔口，返程巡航首次深度扫描无效时不得迈出巡航步。此处“零步”不包括此前已验地面的 B 站离站段。进程退出码 2 表示未全部验收，不能把安全退出当作到站。

同一输出目录可续跑：入口比对当前目录 Python 源文件哈希、Python 版本和参数；已生成结果、轨迹及事件的组跳过仿真，但重新审计。半写目录和源码变更会被拒绝，请保留旧证据再换新目录。它不固定外部模型、依赖包或 GPU 驱动版本。

| 对照 | 正常组实测 | 证据 |
|---|---|---|
| v3：远距抬头取景 | 连续巡航中在约 23 cm 解码 J1，之后丢牌退出；不是到站 | `output/return_j1_v3/audit.json`；`clear/stopped_view_replay.json`（在该结果目录下，只是固定姿态重渲染） |
| v4：加入中距复查视角 | 约 18 cm 成功交接，但站内首轮没有满足近距读牌条件，未迈微调步 | `output/return_j1_v4/audit.json`；`clear/branch/B/return_route/J1/adjust.json` |

v3、v4 的遮牌和深度丢失负例均通过。到站确认保持估计距离 ≤6.5 cm、至少 6 次独立读牌且覆盖至少 1 秒；事后核对停姿、原始图像与轨迹真值。找到红色目标、看到 J1、到达 J1、返回 S 是四个不同的里程碑。本节不代表实机或板端通过。

#### v8 验收通过：S → J1 → B 找到目标 → J1

v5 已读牌但制动后连续五段停留在约 19.8 cm；v6 为已读牌短段加入起步补偿，到站估距仍在 6.5 cm 边界波动；v7 仅把返程 J1 的最后微调上限从 15 改为 17 拍，位置改善，但近距 ID 间歇丢失。v8 仅在初次合格后的 `up_verify` 复查增加 3 倍解码尺度，不用亮斑推断 ID，不接受跨尺度编号冲突。

`output/return_j1_v8/audit.json`：正常组停姿下 6 次原图复读均为 J1，确认窗 1.00 s，窗内轨迹真值最大距离 4.82 cm；巡航 463 拍对应的 479 个待核查地面帧全部匹配。遮牌组在未确认岔口停止、最后一次尝试 0 步；深度失效组返程巡航 0 步。35 项单测通过。这是单一固定仿真起点、布景和光照下的三组验收；不代表不同地形、整机或实地性能。下一段为从本次连续 J1 停姿出发回到 S，另验进主廊的转向、逐拍地面保护、S 连续读牌及故障停车，不能用独立摆位代替连续路线。

### J1 → S 完整回家段：连续仿真检查点

复跑命令：`python run_return_matrix.py --home output/new-home-matrix`（使用新目录）。单独复核保存的轨迹和 PNG：`python home_audit.py output/home_v3`。出口码 2 表示并非三组全通过。回家段从返程 J1 的确认时刻开始，沿主廊反向行进，不重置姿态。地面逐拍回放覆盖离站和巡航，不代表所有任务阶段或实机安全认证。

| 版本 | 正常组最终距 S（事后真值） | 控制器结果 |
|---|---:|---|
| home_v1 | 21.08 cm | 12 段预算用尽，未到站 |
| home_v2 | 11.81 cm | 见过 S 后丢牌停车 |
| home_v3 | 4.71 cm | 追加正前方俯仰扫描后更接近，但仍丢牌，未确认 S |

`output/home_v3/home_audit.json`：正常组回家离站及巡航 570 拍，对应的 588 个地面帧与回放匹配，最后一次丢牌尝试没有再迈步。遮 S 组距 S 23.43 cm 停止，最后一次尝试 0 步；深度失效组从 J1 起没有迈出回家步，两项负例通过。下一步用 `home_v3/clear` 的实际姿态、近距原图和解码结果区分站牌出框、分辨率与姿态漂移；不应改用世界坐标报到站，也不可将终点 4.71 cm 当作通过连续确认窗。

#### home_v4：B 支路完整往返首次通过（固定 MuJoCo 布景）

全程从 S 出发，经 J1 到 B 找到红色标志，然后经 J1 返回 S。home_v3 终扫原图 15 张，即便补充 3 倍尺度也没有读出 S；正前与陡视角出现相反方向的画面截断。home_v4 在已见过 S 且常规扫描耗尽后，最多追加 5 次停姿边缘重取景。接近段最后由 `up_home_edge1` 成功定位 S，再从当时的头部角度开始驻站复查。亮区只用于转头，绝不用于确认站点。

`output/home_v4/home_audit.json`：正常组停姿下连续 6 张原图读出 S，跨度 1.00 s，窗内最大真值距离 4.16 cm；J1 至 S 离站与巡航 570 个行走节拍对应 588 个地面帧，无不匹配。遮 S 时距 S 23.43 cm 停下，最后尝试 0 步；J1 离站深度失效时回家段 0 步。36 项源码回归通过。复跑：`python run_return_matrix.py --home output/new-home-v4`；只读轨迹和 PNG 并重建报告：`python home_audit.py output/home_v4`。尚未覆盖目标位于另一支路、搜索两支路仍不存在、改变布景或实机部署。

### 双支路搜索：B 未见后转查 A（固定布景、连续桌面仿真）

`python two_branch_search.py --fixture A --out output/new-two-branch/A`；`--fixture B` 和 `--fixture absent` 分别放到同一新目录的 B、absent 子目录。三组结束后运行 `python two_branch_audit.py output/new-two-branch` 独立解码原图并复核站牌确认窗。退出码 2 表示未验收，不是“没有目标”。

第一版 `output/two_branch_v1/search_audit.json`：目标在 B 时，两帧均读到红色，直接返航并确认 S；目标在 A 和两站均无目标时，B 的两帧均未见红色，均在返程 J1 确认后选择 inspect_A，但进入 A 通道时因转向制动回摆触发航向保护，未检查 A。第二版仅把跨支路居中修正限制在 0.14 rad，保持航向与地面保护不变；只复跑了目标在 A 的组。`output/two_branch_v2/A/search_diagnosis.json`：能解码 A，但后五段制动后真值距离从 14.65 cm 变到 14.80 cm；达到段数上限，未报告全局搜索结果。下一步拆分接近段的起步、稳定步和制动位移，并重新验收 A 站确认、目标图像及返航，不以解出 A 的编号替代到站。40 项单测通过。

#### 双支路 v3：A 站读牌和目标检查通过，A 返 J1 仍未通过

v2 的分段位移见 `output/two_branch_v2/A/phase_distances_cm.json`。A 端点最后四次停车扫描已满足近距编号条件，但巡航起步和制动抵消推进。v3 对跨支路端点增加限定交接：新鲜近距编号匹配、目标在前且估距 ≤15 cm 时可进入驻站微调；交接不等于到站，不放宽 6.5 cm 连续确认窗。44 项回归通过。

三组重新从 S 起步：见 `output/two_branch_v3/search_audit.json`。B 有目标仍整程通过；A 有目标组 B 两帧未见、A 两帧见红；两站无目标组 B、A 均两帧未见。后两组都已通过 A 到站窗口，但从 A 返 J1 分别因巡航上限、缺少 J1 确认而停下，未报搜索返航完成。`output/two_branch_v3/A_to_J1_diagnosis.json` 保存此返程的分段位置与最后读牌，应分别排查两种停止原因。

#### 双支路 v4：第二次 J1 确认与最终回家分别计分

仅 A 侧返回 J1 时，前方 36–45 cm 的正确编号可提示下一次停扫切换近距视角，不提供运动估计，不授权穿过岔口。正常 12 段外只在当前读牌支持接近时继续，最多 18 段，不放宽航向和驻站确认门槛。`output/two_branch_v4/search_audit.json` 为三种布置从 S 起步的独立审计。B 组完整通过；A 组首次确认第二次 J1 并作出 found_A 决策，但在 J1→S 离站时触发航向保护；absent 组已确认两站并各留两帧无红色图像，但 A→J1 仍达到预算上限。不能把后两组标为整程通过。`output/two_branch_v4/return_diagnosis.json` 保留最后读牌、分段距离和回家离站数据。45 项源码单测通过。


#### 双支路 v5/v6：离站航向预补偿单变量对照

v5 给连续读牌距离近似不变的 A→J1 段追加最多 12 拍（总上限 48）。有目标及无目标组各触发四次，`output/two_branch_v5/pulse_floor_replay.json` 中相应 160、181 个地面帧全部匹配，但前者未确认 J1，后者触发航向保护。这项步数补偿已撤回；B 组仍完整通过。

v6 只复跑 A 有目标组，沿用 v4 的接近步数，仅在查过两个站点后的 J1 回家转向施加 5° 转向预补偿。B 与 A 的目标图像、第二次 J1 均通过回放。相比 v4，第一次回家步的误差由 -7.4° 变为 -3.68°，离站行走从 13 拍到 24 拍，但仍触发原航向保护，未回 S。见 `output/two_branch_v6/A/audit.json` 与 `heading_comparison.json`（在同目录下）。下一项应检查迈步中的转向命令是否饱和、实际角速度响应与步态相位，而非继续增加固定预补偿角。


#### 双支路 v7：提前制动与有界重对准（A 目标，纯仿真）

v6 的 24 拍中，重建的转向指令有 15 拍饱和、18 拍与实际偏航角速度方向相反；来源为控制公式及相邻 qpos，接触状态是逐姿态重算而非原始传感器记录。详见 `output/two_branch_v6/A/yaw_response.json`。v7 仅在查过两个站点后的 J1 回家离站段，若行走中误差超过 0.16 rad 则提前刹车，0.22 rad 硬保护不变；最多重对准两次，每次重置地面证据后重新起步。累计第 13、34、44 拍后制动，均 held，但最终达到恢复上限，未返回 S。v6/v7 离站至终止沿主廊的净进度为 13.27/10.92 cm；v7 的 50 个待核查地面帧不匹配数为 0。报告 `output/two_branch_v7/A/restart_replay.json`。不能以行走拍数增加代表路线性能提升。
v7 仅作为对照，复跑用 `python two_branch_search.py --fixture A --recenter --out output/new-recenter/A`。不带 `--recenter` 时不启用提前制动重对准。


#### 双支路 v8：目标位于 A 的整程回家通过（固定仿真）

配对实验 `yaw_pair_bench.py output/two_branch_v6/A output/new-yaw-pair` 从同一离站状态固定前进和头部指令，只替换偏航输入。v6 原轨迹与复制状态回放的最大 qpos 误差均为 0。负/零/正转向在 24 拍内分别偏转 +5.41° / +20.23° / +25.85°，不支持简单反转转向符号；降低前进指令没有同时改善位移和航向。原始数据：`output/yaw_pair_v2/paired_response.json`。

复跑 `python two_branch_search.py --fixture A --early-steer --out output/new-early-steer/A`。只在搜索两站后的回家离站前 24 个行走节拍将比例增益由 6 改为 10，转向上限与航向保护不变，不开启提前制动。`output/two_branch_v8/A/audit.json` 验证 B 两帧无红、A 两帧见红、两次返 J1 及最终 S 到站；`departure_replay.json` 中回家离站 128 拍对应 130 个地面帧全部匹配，S 窗内真值距离最大 5.68 cm。v8 仅跑了 A 有目标组，未解决无目标路线的第二次 J1 确认；非实机验收。


#### 双支路 v9：无目标组确认第二次 J1，返程巡航尚未通过

三组均加 `--early-steer` 从 S 重跑，`output/two_branch_v9/search_audit.json` 同版核验 A/B 目标组完整通过。无目标组在 A 侧返回 J1 时连续两次近距估计变化不足 3 mm 且当前估距不超过 16.5 cm，追加一次停姿近距扫视，只有新的匹配近距编号、目标在前且估距不超过 17 cm 才交接站内微调；未读到则停止。此条件不替代 6.5 cm 连续到站窗。无目标组两站各两帧有效未见红色，第二次 J1 窗通过，动作 `not_seen_at_either`，没有误报回家。离站 128 拍后，在回家巡航段 0（从 0 计数）触发航向保护；该次尝试 0 个行走节拍，最终距 S 56.91 cm。见 `output/two_branch_v9/absent/home_breakpoint.json`。46 项回归通过。


#### 双支路 v10：固定场景三种目标布置均完成搜索与返航

三组使用相同代码及 `--early-steer`，从 S 连续起步。仅回家首个巡航段新增 0.14 rad 的居中修正上限（已有 A/B 跨支路限幅不变），没有改变航向、地面和连续读牌保护。无目标组首段从 v9 的 0 步停车变为完整 68 拍，70 个地面帧与回放匹配；S 站停姿下 6 帧原图确认，跨度 1.00 s，窗内真值最大距离 4.14 cm。A/B 有目标组均识别正确并返回 S。证据 `output/two_branch_v10/search_audit.json`、`first_home_replay.json`（在同目录下）和 `absent/S_confirmation.json`。46 项回归通过。本组不是实物验收或随机布局泛化评测。

PowerShell 复跑（输出根目录必须是新目录）：
```powershell
$r='output/new-v10'
if(Test-Path $r){throw 'Use a fresh output directory'}
foreach($c in 'B','A','absent'){python two_branch_search.py --fixture $c --early-steer --out "$r/$c"; if($LASTEXITCODE){throw "failed: $c"}}
python two_branch_audit.py $r
python first_home_replay.py $r
```

#### 单变量扰动：起步偏航 +3°、B 支路加长 5 cm

v10 为固定条件下的三目标布置通过基线。`output/generalization_v1` 在相同 `--early-steer` 配置下分别只改变起步航向或 B 支路长度，A/B/absent 共六组均止于首条 B 支路六段巡航上限，未开始检查目标。各组 `fixture.json` 记录实测初始航向、模型站牌坐标；改变支路长度时，站牌及目标随端墙移动，审计使用实际生成的站牌坐标。比较见 `patrol_comparison.json`。

v2 只复跑两种扰动的 B 有目标样本，不增加巡航步数。在第六段正常制动且已启用对准和目标检查时，允许一次驻站检查，仍须通过原有视觉确认。偏航组通过 B、两帧见红、返回 J1，但未确认 S（终点距 S 17.70 cm）；加长组在首次驻站扫描未读到 B，零微调脉冲，终点距 B 9.65 cm。不能将距离接近等同于任务通过，也不能把 v2 的两个样本外推给另四组。报告：`output/generalization_v2/B_audit.json`、`breakpoints.json`。46 项源码测试通过。

用新目录分别运行 `python two_branch_search.py --fixture B --early-steer --start-yaw-deg 3 --out output/new-yaw3/B` 和 `python two_branch_search.py --fixture B --early-steer --east-delta 0.05 --out output/new-east5/B`。复跑整组时将 fixture 和子目录同步改为 A、absent，再对相应输出根目录运行 `python two_branch_audit.py`。这些输出都是仿真证据，不是实机验收。

#### 扰动 v3：B 有目标的两个样本

原图与固定姿态重渲染见 `output/generalization_v2/camera_replay.json`。加长 B 支路时，末张边缘复查图 up_edge4 在 3 倍尺度可解码；偏航组最后五张 S 站图的四角投影均未完整入框。模型真值仅用于离线诊断。v3 在预算耗尽的 B 站边缘复查中补充 3 倍解码；S 的 36–45 cm 正确读牌可提示下一轮停车取景，不提供运动估计。

`output/generalization_v3/B_audit.json`：目标在 B、起步 +3° 的单个样本完整通过（B 两帧红色、返 J1、最终 S）。B 支路加长 5 cm 的样本在 up_edge4 首次得到 6.26 cm 合格估距，无微调脉冲，但后续 19 张在线确认帧均未取得合格编号；全 20 张离线补充解码只读回最初两张，不能替代几何与连续窗口，终止于 `adjust_confirmation_lost`。逐帧报告 `output/generalization_v3/east5/B/branch/B/confirmation_replay.json`。仍应测试能维持边界余量的连续取景；此轮未复测其余四组及固定基线。46 项回归通过。


#### 扰动 v4/v5：区分边缘确认窗与普通确认窗

目标在 B，加长 5 cm 时首帧 up_edge4 的上边距仅 0.7 像素，默认恢复随后反复摆动。v4 对合格编号做一次四角居中修正，加长组通过 B，但普通窗口也受到影响，+3° 偏航组整程退化。v5 仅在边缘视角启动的确认窗口内启用四角修正和后续 3 倍复查，原连续确认门槛不变。+3° 组零次修正，识别并返回 S；加长组一次修正，在 1.00 秒内连续 6 帧确认 B，目标两帧见红，但在返 J1 的第 0 段（从 0 计数）触发航向保护，该段实际行走 37 拍。报告 `output/generalization_v5/B_audit.json` 与 `confirmation_and_stop.json`（在同目录下）。仅复测两个 B 有目标样本，未代表其他布置或硬件性能。

#### 扰动 v6：B→J1 首段航向偏差提前停扫（实验选项）

`--drift-rescan` 默认关闭。只在第一次返 J1 的首个巡航段，已经行走至少 20 拍且连续 3 次航向误差绝对值超过 0.15 rad 时，允许一次提前制动。制动必须 held，下一段重新扫站牌、两侧距离和地面；0.22 rad 硬保护与整程段数预算不变。

新目录复跑：`python two_branch_search.py --fixture B --early-steer --drift-rescan --east-delta 0.05 --out output/new-drift-east/B`；另以 `--start-yaw-deg 3` 替代 `--east-delta 0.05` 测偏航对照。加长组在首段第 25 拍、误差 −9.21° 时制动并停稳；恢复步前 15422–15424 三帧重渲染均为 clear，与日志一致。之后读到 J1（前方约 18.69 cm），最后一轮未重新取得编号，停止时距 J1 真值 16.41 cm，该轮 0 步，未到站。偏航组不触发停扫且整程通过。证据 `output/generalization_v6/B_audit.json` 与 `rescan_evidence.json`（在同目录下）。本轮两组均为 B 有目标的单个连续仿真样本；46 项源码测试通过。


#### 扰动 v7：B 支路加长后的 J1 原地复查

沿用 v6 命令和实验开关 `--drift-rescan`。B→J1 先前已读到 20 cm 内的站牌、常规停车扫描全部就绪却未再定位时，允许一次最多四个近距视角的原地复查。只接受新图像近距编号与几何估距匹配；没有证据不继续走，交接不等于到站。加长 5 cm、目标在 B：独立复核 J1 窗口 6 帧、1.00 s，最大真值距离 4.73 cm。随后回 S 用完 12 段预算，最后停车距 S 12.99 cm，未报到家。+3° 偏航 B 样本仍整程通过。报告 `output/generalization_v7/B_audit.json` 与 `east5/B/J1_and_home_progress.json`（在同目录下）。本轮两组均从 S 连续起步，46 项源码回归通过。


#### 扰动 v8：六组整程同版审计

S 停扫在两次相邻巡航中都获得匹配的近距 S 编号，当前估距在 (10,12] cm、两次差值不超过 3 mm 且在前方时，交接既有驻站微调。不用旧读数批准迈步或代替六帧确认窗。两种扰动各自测试 B/A/absent，均启用 `--early-steer --drift-rescan`。B 有目标两组完整通过；偏航 +3° 的 A 有目标组识别红色后停在 A→J1 复查，无目标组止于 A 微调上限。B 支路加长 5 cm 的 A 有目标、无目标两组均止于转查 A 的巡航预算上限。详见 `output/generalization_v8/matrix_summary.json` 及各变体的 `search_audit.json`。46 项源码测试通过。每个条件仅一次确定性仿真，不能解释为成功概率。

#### 扰动 v9/v10：转查 A 时的停姿定向复查

跨支路接近端点时，若相邻两轮都定位到正前方目标牌、当前估距 ≤16.5 cm 且变化 <3 mm，允许一次最多四视角的停姿复查。旧估计只确定取景方向；只有 `ready` 的新图同时满足近距编号、几何估距 ≤17 cm、目标仍在前方才允许交接。否则终止该次搜索，不再行走。交接后仍需驻站微调独立取得 6.5 cm、至少六张原图、跨度至少 1 秒的确认窗；不改地面、航向或停稳保护。

v9 的 B 支路加长 5 cm / A 有目标样本在第 9 次停车（从 0 计数）触发复查。四帧均 `ready`，仅末帧读到 A（约 15.5 cm），但仰角 63.9° 未达 65° 近距门槛，停在 A 外，没有进入微调。证据见 `output/generalization_v9/east5/A/branch/cross/endpoint09/views.json`。`live_rescan_replay.json` 用该次复查实际开始、结束的机身姿态重渲染，相同的轻偏头候选在两姿态下均可取得合格图像。这只是静态光学证据。v10 按此调整四个视角的角度与次序，保持判定和预算；须以新一轮连续动力学验证，不能继承静态或 v9 结果。48 项源码测试通过，未接实机。

矩阵复跑（PowerShell，使用新目录；退出码 2 表示本样本未通过验收，仍继续其他样本）：

```powershell
$root='output/new-endpoint-matrix'
if (Test-Path $root) { throw 'Use a fresh output directory' }
foreach ($variant in 'fixed','yaw3','east5') {
    $argsForVariant = switch ($variant) {
        'yaw3'  { '--drift-rescan'; '--start-yaw-deg'; '3' }
        'east5' { '--drift-rescan'; '--east-delta'; '0.05' }
    }
    foreach ($fixture in 'B','A','absent') {
        python two_branch_search.py --fixture $fixture --early-steer --out "$root/$variant/$fixture" @argsForVariant
        if ($LASTEXITCODE -notin 0,2) { throw "Simulation error: $variant/$fixture" }
    }
}
python perturbation_audit.py $root
```

`matrix_audit.json` 区分缺产物、已审计未通过及完整通过；同时列出停扫、各站到站和目标图像。固定场景沿用原固定基线配置（不加 `--drift-rescan`）；两扰动沿用 v8 配置，每个格子一次确定性仿真。

**v9 整矩阵**（`output/generalization_v9/matrix_audit.json`）：4/9 整程通过。固定 B、固定 A、偏航 B、加长 B 通过；固定无目标止于回 S 巡航上限，偏航 A 止于回 J1 的近距复查，偏航无目标止于 A 微调上限，加长 A 和加长无目标止于 A 原地复查。

**v10 单变量复跑**（`output/generalization_v10/east5/A/`）：第二个定向视角 `up_lost_level` 以 70.5° 仰角取得 A 的新近距图像，横向几何估距约 15.3 cm，随后执行独立驻站微调。该组走完两个受保护的微调脉冲，终止在距 A 真值约 10.85 cm 处，未确认 A、未检查 A 目标、未返航。停扫证据在 `branch/cross/endpoint09/views.json`，微调证据在 `branch/cross/A/adjust.json`。此版本只复跑一组。

**v11 对照**：固定场景保留原 S 停扫策略（不让 36–45 cm 的远距 S 编号改变下轮视角优先级）；两条扰动路线保留该取景提示。扰动跨支路的端点微调在首个有效的新近距定位后直接取地面帧，不继续扫剩余上视角，以减少站姿漂移。已开始几何确认窗的视角不跳过；地面未就绪、未知或被挡均不允许走，确认窗、里程估计校验和微调步数上限不变。v11 冻结时 50 项源码回归通过（当前 52 项）。结果保留在 `output/generalization_v11/`，不能用前一版本的通过结果代替同版矩阵。

#### 双支路 v11 整矩阵：6/9 通过，两处失败都落在 A 端受限转身

同版源码（哈希见 `output/generalization_v11/source_hashes.json`）跑满九格，`output/generalization_v11/matrix_audit.json` 为 6/9：固定场景 B/A/无目标三组全部通过；偏航 +3° 的 B、无目标通过，A 有目标止于回家首段航向保护（该段 0 个行走节拍）；B 加长 5 cm 的 B 通过，A 有目标与无目标都在 A 端点微调的同一次转身失败。相比 v9 的 4/9，多出固定无目标、偏航无目标两组；固定无目标组的首次回家巡航为 68 拍、70 个地面帧全部匹配（`fixed/first_home_replay.json`），偏航无目标组同样 68/70。

`output/generalization_v11/east5/A/branch/cross/A/adjust.json`：跨支路复查在 `up_home_edge1` 以约 15.4 cm、23.9° 偏差定位 A，随后做一次 17.21° 受限转身（实转 20.48°，制动 held）和两次脉冲；第二次转身请求 31.34°，接近 `MAX_TURN` 33° 上限，160 拍只累计 28.33°，返回 `timeout`。同一段轨迹 qpos 显示前 1.0 s 已转到 28.1°，之后回摆到 25.5°、再到 30.4°，停在 28.3° 附近，160 拍内未满足 ±1.83° 停止条件。v14 的控制器误差轨迹随后证明这是预算差一拍切断，不是姿态转不动（见下一节）。这是微调转向的预算/控制问题，不是站牌没读出来。`east5/absent` 与 `east5/A` 在目标检查前轨迹逐拍相同，因此同点失败，最终都停在距 A 真值约 9.02 cm 处。`output/generalization_v11/remaining_failures.json` 保存断点与轨迹重建数值；重建角度不等于控制器在制动前实际读取的姿态。

复跑同一矩阵（新目录；退出码 2 表示该格未通过，脚本应继续跑其余格）：

```powershell
$root='output/new-v11'
if (Test-Path $root) { throw 'Use a fresh output directory' }
foreach ($variant in 'fixed','yaw3','east5') {
    $argsForVariant = switch ($variant) {
        'yaw3'  { '--drift-rescan'; '--start-yaw-deg'; '3' }
        'east5' { '--drift-rescan'; '--east-delta'; '0.05' }
    }
    foreach ($fixture in 'B','A','absent') {
        python two_branch_search.py --fixture $fixture --early-steer --out "$root/$variant/$fixture" @argsForVariant
        if ($LASTEXITCODE -notin 0,2) { throw "Simulation error: $variant/$fixture" }
    }
}
python perturbation_audit.py $root
```

#### v14：受限转身拍数放到 200（单格对照）

`output/generalization_v14/east5/A/` 是 v11 行为加 `--adjust-turn-ticks 200`，只改超时预算，确认窗、地面与航向门槛不动。第一次 17.21° 转身 35 拍 aligned；两次脉冲后第二次请求 31.34°，在与此前 160 拍版**完全相同的前 160 拍轨迹**上第 160 拍残差仍是 3.00°，第 161 拍读到 1.03° 判 aligned，制动 `held`。`adjust.json` 新增的 `turn_trace` 显示：误差在 60–90 拍停在 3.15° 附近，之后缓慢升到 6.04°，末段才收敛——160 拍是差一拍切断，不是姿态转不动。

转身通过后，该组在里程计约 10.4 cm 处返回 `adjust_limit`：两次前进脉冲已经用尽，6.5 cm 连续确认窗还没开始。新的断点是微调前进脉冲的次数上限，而不再是转向。见 `output/generalization_v14/east5/A/branch/cross/A/adjust.json` 的 `turn_trace` 与末尾 `decision`。

#### 矩阵口径与已知宽松处（独立复核）

9 格审计结论经独立复跑函数级确认一致（6/9）；每个通过格的站牌确认窗都是 6 张互不重复原图、跨度 1.000 s、真值最大距离 6.04/6.26 cm 以内，返航 S 均为 `visual_arrival`。三点需要记住：

- `east5/A` 与 `east5/absent` 的 `trajectory.npz` 逐字节相同、`cross/A/adjust.json` 逐条相同：A 侧失败是同一次行为，被记了两次；这两格没有检验“A 有无红色目标”的差别。
- `return_j1_audit.arrival_window` 对真值的到站门槛写的是 `max_range<=8` cm，比验收口径 6.5 cm 宽 1.5 cm；现已收紧为 **<=6.5 cm** 并重跑 v11/v16/v26/v30 四套矩阵审计：**通过数一个都没变**（6/9、7/9、4/9、6/9），实测最大真值距离 6.26 cm，结论不再依赖那 1.5 cm 余量。
- `first_home_replay.json` 在每个 variant 目录下各有一份，只有回家段真正开始的格子才有意义；`yaw3/A` 是 walk=0、frames=0，`east5` 两格直接 `StopIteration`，不能用它们支撑“无目标组全匹配”。

#### v15：微调前进脉冲放到 3（单格对照）

`output/generalization_v15/east5/A/` 在 v14 之上只把 `--adjust-walk-pulses` 由 2 放到 3。A 端 `cross_return_junction` 在 tick 48944 返回 `visual_arrival`（6 帧连续确认窗通过），tick 49101 `target_found`——加长 5 cm 布置下 A 站确认与目标检查首次通过。此前两版都是在 A 端点微调阶段失败，v15 越过了这个瓶颈。

随后 A→J1 返程在 tick 50622 以 `junction1_return_cruise_end` / `mid_heading_guard` 结束：该段 68 拍预算只走了 32 个行走拍，其余是转身与取景姿态拍；`mid_plan` 的 aim −94.79°、居中修正 −0.0835 rad。也就是说剩下的失败与偏航组同源：返程巡航中段航向误差累积到 0.22 rad 触发保护停车，不是站点确认、目标读取或微调的问题。

#### 双支路 v16 整矩阵：7/9（微调预算 + 返程段增益）

配置：`--early-steer --adjust-turn-ticks 200 --adjust-walk-pulses 3 --early-steer-return`，扰动组再加各自的 `--drift-rescan --start-yaw-deg 3` / `--east-delta 0.05`。同版九格 `output/generalization_v16/matrix_audit.json` 为 **7/9**：

- **通过**：固定 B、固定 A、偏航 B、偏航无目标、加长 B、加长 A、加长无目标。加长 A/无目标两组各用了一次端点复查，A 站确认窗走 `visual_arrival`，加长 A 组目标两帧红色。
- **未通过**：固定无目标（`incomplete_return_mid_heading_guard`，A→J1 返程第 5 段）、偏航 A 有目标（`incomplete_return_mid_heading_guard`）。

与 v11 的 6/9 相比，加长布置三格（含 A 站确认与目标检查）全部打通；但固定无目标组从通过退化为失败：A 站微调多走一次脉冲改变了离站姿态，A→J1 返程走到第 5 段时航向误差累积到 0.22 rad。两处失败同因——陀螺积分航向在长返程上累积偏差，而不是站点或目标判断出错。

`--zupt`（用站立姿态的陀螺均值估计零偏并扣除）已实现并测过三格（`output/generalization_v17/`）：固定无目标、偏航 A、加长 A 全部在更早的 `floor_blocked` 失败，**负结果，不采用**。说明偏差不是简单的常值零偏，扣均值反而破坏了绝对航向。

下一步：用平行墙做绝对参考的中段重锚（转身并停稳后重新扫左右墙，用视觉得到的残余偏角修正航向估计，再判定是否允许迈步），不改 0.22 rad 保护、不信任命令值本身；实现后先跑固定无目标与偏航 A 两格，再整矩阵。

#### v18/v19 两个负结果：墙距重锚与全段重规划都不解决航向漂移

**v18 墙距重锚（`--return-reanchor`）**：停稳转身后再扫一次左右墙，用 `atan2((left-right)/2, max(.12, front-.36))` 当残余偏角修正陀螺航向估计（`output/generalization_v18/`）。固定无目标与偏航 A 两格都直接停在 `mid_reanchor_offset`：偏角超过 0.20 rad 上限。原因是墙距差同时包含横向位置偏差和航向偏差，刚转完身时两者不可分离，用单一公式反解会把横向偏差当成航向误差。**不采用**。

**v19 全段重规划（把 v6 的 `--drift-rescan` 从只作用于第一次返 J1 扩到所有返程段）**：两格都越过了原来的 `mid_heading_guard`，但固定无目标随后停在 `return_J1_lost_rescan_not_near`（第 5 段之后再定位失败），偏航 A 用满 12 段预算停在 `return_J1_limit`。每段重扫都会重新给出 aim，但没有消除陀螺漂移本身，只是把失败推迟到段数上限。**不采用**，代码里的 `replan_on_drift` 仍只作用于第一次返 J1（与 v6 一致）。

两个负结果共同指向同一结论：返程失败的根因是仿真里行走时的偏航控制权限不足（v7 量到 24 拍中 15 拍转向饱和、18 拍指令与实际角速度反号），而不是站点确认、目标读取或微调预算。要真正打通这两格，需要改进步态/转向控制或航向估计，而不是继续加保护逻辑。姿态候选的口径也据此修正：第 274 轮并非「转向指标回退」，而是转向角误差改善（107.87°→42.04°）但动作通过率与 90° 路口回退（24/24→17/24，长右转 12→6），`decision.json` 为 `keep_baseline`、`hardware_approved:false`，默认仍用第 239 轮。

#### 航向误差预算标定（只读复核，`output/generalization_v16/fixed/absent`）

- **墙距差不能反解航向误差**：`off=atan2((left-right)/2, front-.36)` 与控制器实际用的 `bias=atan2((left-right)/2,.48)` 只差一个随 `front` 变化的尺度（约 3–5 倍，同号），而 `off` 与陀螺估计误差 `X` 的相关只有 0.16。也就是说它测量的是已经写进 `aim` 的居中偏置，判“偏角过大”是必然的，重锚方向本身不成立。
- **逐拍漂移接近 0**：做对 1 拍对齐后，逐行走拍漂移均值 −6e-6 rad/tick（−0.02 °/s），各 burst ±0.3 °/s、符号不一致、不随段落累积；陀螺尺度约 0.978。误差预算主要来自转身收敛容差 ±0.035 rad 与长时间停扫期的慢偏置，`X` 在各段为 −0.02…−0.13 rad。
- **guard 触发是真实偏差叠加估计偏差**：v16 固定无目标第 6 段（cruise05）触发时真实航向已偏 0.233 rad、估计只认 0.11 rad，`X=−0.13` 占掉 0.22 门限的 60%。
- **wz 权限弱**：逐拍 `sign(wz)` 与真实偏航率同号只有 50%，`corr≈0.12`，饱和比例 35%（个别段 71%），只在约 1 s 平均尺度上有效。

结论：修正方向应是航向估计（真正的零偏/尺度标定，或标签 bearing 绝对锚），而不是用墙距差或放宽 0.22 rad；`--zupt` 那次实现扣掉了站立期的均值但在首段就把整条路线带偏（三格 `floor_blocked`），说明现有 aim/axis 常数是在带漂移的估计下标定的，改估计器要同时复核这些常数。

#### v20 陀螺尺度标定：单独改估计器同样在首段失败

用标定值把积分偏航乘 1.0225（实测尺度 0.978）后复跑固定无目标与偏航 A（`output/generalization_v20/`）：两格都在**第一段离站转向**就停在 `departure_heading`，没有走到返程。也就是说，返程长段误差虽然被尺度误差放大，但直接改估计器会先破坏出站阶段的转向目标——`axis`、`lead_deg`、转身目标这些常数是在未修正的估计下标定的，必须与估计器一起重新标定，而不能单点替换。

至此四个估计器/重规划方向（`--zupt`、墙距重锚、全段重规划、陀螺尺度）全部为负结果，且都指向同一条结论：**在不重新标定整条航向链的前提下，7/9 是这套控制与仿真的稳定上限**；要再前进，需要把「视觉标签绝对朝向（PnP 给出的标签法向）→ 航向修正 → axis/lead 常数复核」作为一个整体来做。

#### v21/v22 中段转向增益与提前收油：把失败从“触发保护”推到“走不到”

- **v21 `--mid-steer-gain 10`**（`output/generalization_v21/`）：固定无目标改停在 `return_J1_limit`（12 段预算用尽），偏航 A 仍 `mid_heading_guard`。
- **v22 `--mid-turn-stop 0.085`**（转身提前 0.085 rad 收油、让制动滑行补上，`output/generalization_v22/`）：两格都不再触发航向保护，但都改停在 `return_J1_limit`，终点在 J1 附近（约 [1.22, −0.13]）却始终拿不到 J1 的 approach 锁。

两轮都说明：航向估计偏差 `X` 确实可以被“更早收油”压住（保护不再误触发），但代价是每段末的残余偏角让前进效率下降，12 段预算内到不了 J1。也就是说，失败点从“保护误伤”变成“推进不足”，仍未解决，**不采用**。

这条记录的价值是把剩余问题定性了：不是到站/目标/微调，也不是保护阈值，而是**航向反馈与推进效率的联合标定**。在该联合标定完成前，v16 的 7/9 是这套仿真可复现的上限；任何为了凑 9/9 而放宽 0.22 rad 保护或增加段数预算的做法都不采纳。

**v23 组合（gain 10 + turn-stop 0.085）**：仍是 `return_J1_limit` / `return_J1_missing`，两格终点都在 J1 附近 [1.24, −0.14] 左右却锁不住。到这一版可以确定：继续在中段控制参数上做单变量或组合都不会收敛，六个方向全部负结果。

#### 标签航向锚：离线可行性已验证（80 样本，σ=0.19°）

场景里的 plate/tag 都由 `box(pos)` 生成、没有任何旋转，因此严格轴对齐：标签平面内 **+x 就是世界 +x**。把 `solvePnP` 的 `R·[1,0,0]` 经 `cam_xmat` 换到机身系、投影到水平面得到方位角 `az`，则**绝对航向 h = −az**（法向只给俯仰/滚转，不含航向）。

- 80 个已存视角（3 次运行、S/J1/A/B 四站、抬头 68–88°、距离 0.31–0.34 m）与 qpos 真值比对：误差均值 **−0.002°**、σ **0.19°**、最大 **0.70°**；同一图像重复解算 0.000°；机身滚转 3.5° 不进航向（机身系锚定）。
- 已知坑：①相机绕光轴滚转误差 **1:1** 进航向；②方形轮廓有 **90° 歧义**，重投影误差看不出来，必须用真值一次性锁定轴向约定；③近天顶时 IPPE 两解只差 2–7°（主要影响倾角），斜视时差 47–49° 可分辨；④实机标签安装偏置 1:1 进航向。
- 代码里已落地纯函数 `station_adjust.plate_heading(rvec, cam_xmat)` 与 `test_plate_heading.py`（66 项测试通过），**实时渲染验证通过**：`Bench('A')` 站在 (1.2,1.3)、抬头 85°，机身航向 0/−5.73°/+11.46° 三个姿态下，视觉航向与真值误差 ≤0.06°；更大的机身偏角会让标签出框，属取景限制而非算法问题。
- 接进控制的方法：`station_adjust.sequence(..., anchor=...)` 在每次站内确认的第一帧合格定位时调用一次 `anchor(heading)`，`return_route.reach_junction(..., tag_anchor=True)` 把 `yaw.rebase` 传进去（`--tag-anchor` 开关，默认关）。`test_tag_anchor.py` 覆盖「每站只锚一次」与关闭时无副作用。

下一步：用实时渲染验证 `plate_heading`（而不是存图），确认后在返程离站前用标签锚把陀螺航向钉到绝对朝向，并同步复核 `axis`／`lead_deg`／转身目标常数，再跑同版九格矩阵。

#### v24–v26 标签锚实测：锚点很准，但单独接入会把失败搬到别的格

- **v24**（v16 配置 + `--tag-anchor`）：偏航 A 有目标**整程通过**（`found_A_home_confirmed`，S 站 `visual_arrival`），固定无目标进到回家段第 2 段停在 `near_end_unverified`（front 0.556 m < 0.60 m 门限、S 未进 approach）。
- **v25**（固定无目标再加 `--drift-rescan`）：改停在 A 站 `adjust_stop_drift_or_motion`；同批 `east5/A` 加锚后从通过变成 `return_heading_guard`。
- **v26 整矩阵**（v16 配置 + 锚，九格同版）：**只有 4/9**，反而低于 v16 的 7/9——`yaw3/B`、`east5/B`、`east5/A`、`east5/absent` 全部退化，失败点分散在 `mid_heading_guard`、`mid_floor_unknown`、`A_adjust_out_of_cone`。

锚点本身是准的：`output/generalization_v24/yaw3/A` 与 `v25/east5/A` 的 `heading_anchor` 事件与同一拍 qpos 真值逐条比对，差 **≤0.2°**（A 107.9/108.0、S −149.9/−149.7、J1 98.9/98.9、J1 −68.4/−68.2、A 96.6/96.5、J1 104.4/104.6）。所以问题不在测量，而在**控制常数是按带漂移的估计标定的**：一旦把估计钉到真值，`axis`/`lead_deg`/转向目标就需要重新联合标定，否则原本压线通过的格会翻车。这与 v20 陀螺尺度、`--zupt` 的结论完全一致。

结论：v16 的 7/9 仍是当前最优同版矩阵；锚能力已验证可用，但在完成联合标定之前不能单独开启。下一步要么做 `axis`/`lead_deg`/`yaw_gain` 的联合扫描（锚常开、以九格全过为目标），要么转向目标里的语音/姿态模型迭代分支。

#### v27 平滑锚：`--anchor-blend 0.02` 把修正摊到每拍 0.02 rad

- 加长 B 有目标从 v26 的失败变为**整程通过**（`found_B_home_confirmed`）；
- 但偏航 A 从通过变 `return_A_missing`，加长 A 仍 `mid_heading_guard`。

也就是说「即时锚」和「平滑锚」各自能救不同的格：即时锚救偏航 A，平滑锚救加长 B——这套仿真的返程已经处在逐格翻转的临界区，单参数无法同时稳住九格。据此把 `--tag-anchor` 的作用域收窄为**只在端点站（A/B）确认时锚**（J1/S 不锚），并用 v28 九格矩阵验证；`--anchor-blend` 保留为独立开关。

**v28（端点站才算锚）九格：只有 3/9**——`fixed/A`、`fixed/absent`、`yaw3/A`、`yaw3/absent`、`east5/A`、`east5/absent` 全部退化，失败集中在 `return_J1_adjust_marker_missing`／`confirmation_lost`：A 站锚了、J1 站没锚，两站之间出现参考系错位，J1 的驻站微调连牌都读不到。比全站锚（4/9）和 v16（7/9）都差。

至此锚的三种作用域（全站即时、全站平滑、仅端点站）都已实测，全部低于 v16 的 7/9。结论固化为：**在 `axis`／`lead_deg`／转向目标与航向估计完成联合标定之前，开启标签锚会净降低矩阵通过数**；v16 是当前可复现上限。

#### v29/v30 死区锚（|偏差|>0.08 rad 才锚）：单格很稳，整矩阵待验

思路是「只在真的偏了才纠正」，把小幅噪声留给已经标定过的常数：

- **v29 仅端点站 + 死区**：`east5/A`、`east5/B` 两格**通过**；`yaw3/A` 停在 `return_J1_adjust_confirmation_lost`（A 锚了、J1 没锚，参考系错位）。
- **v30 全站 + 死区**：`east5/A` **通过**（与 v29 同结果）；`yaw3/A` 仍 `J1_adjust_confirmation_lost`——说明该格需要「每次全量纠正」（v24 全站即时锚能过），而死区恰好跳过了它需要的那次小修正。

单格层面已经出现「同一配置能让 2/3 探针通过」的组合，因此用 v30 配置跑满九格矩阵验收（`output/generalization_v30/matrix_audit.json`）。若仍低于 7/9，则锚这条线到此为止，转向语音/姿态门槛补强。

**结果：v30 九格 = 6/9**（`fixed/absent`、`yaw3/A`、`yaw3/absent` 未过，其余六格通过；`east5/A` 与 `east5/absent` 各用一次端点复查）。连同 v24（单格过偏航 A）、v26（4/9）、v27（单格过加长 B）、v28（3/9）与 v29（两格探针通过），锚这条线一共试了六种作用域/平滑/死区组合，**没有任何一种超过 v16 的 7/9**。

另测 **v34 一次性站姿重对准**（`--return-reaim`，修掉重触发问题后）：偏航 A 变 `return_A_missing`、固定无目标变 `return_J1_adjust_marker_missing`，两格都退化为站内读牌失败。**不采用**。

#### 参数敏感性：10 套配置的通过集合，以及为什么 7/9 是上限

| 版本 | 关键变化 | 结果 |
|---|---|---|
| v11 | 基线 | 6/9 |
| v16 | +turn 200 +walk 3 +early-steer-return | **7/9**（当前最优） |
| v24 | 全站即时锚（单格对照） | 偏航 A 单格通过 |
| v26 | 全站即时锚 | 4/9 |
| v27 | 全站平滑锚 `--anchor-blend .02` | 加长 B 单格通过 |
| v28 | 仅端点站锚 | 3/9 |
| v29/v30 | 死区锚（端点/全站） | 单格 2/3 通过；九格 6/9 |
| v34 | 一次性站姿重对准 | 两格探针均失败 |
| v35 | 自适应第 3 次脉冲（只在 >12 cm 时） | 固定无目标不变，加长 A 仍 `adjust_limit` |
| v36/v37 | 去掉/自适应 `early-steer-return` | 去掉后固定无目标**通过**，但加长 A 失去支撑；自适应阈值 0.08 仍是固定无目标失败 |

**判别性关键证据**：A→J1 出发段前 24 拍的航向误差在「通过」和「失败」的格里几乎相同——`v16 fixed/absent`（失败）首拍 1.7°、峰值 4.6°、均值 2.5°；`v16 east5/A`（通过）1.8°/4.3°/2.2°；`v36a fixed/absent`（通过）1.7°/4.3°/3.0°。也就是说，`early-steer-return` 的增益 10 与 6 之间不是由误差大小决定的，而是**混沌式地改写轨迹**：同一段误差统计下，一格通过、一格在第五段触发保护。

结论：这套仿真在返程已经处在逐格翻转的临界区，10 套配置里没有一套同时稳住九格。继续调参的期望收益接近零；要突破只能换控制律（步态偏航权限）或做航向估计与常数的联合标定，两者都超出「改开关」的范围。**7/9 记为当前可复现上限。**

**v38 段内重对准**（`--mid-realign`：巡航中 |航向误差|>0.16 rad 时制动、原地转到同一 aim、重新取 3 帧 clear 地面后继续，单段最多 2 次，0.22 保护不变）：固定无目标与偏航 A 都改停在 `mid_floor_unknown`（位置分别在 B 支路与主廊中部），没有接近九格。**不采用**，第 11 个方向同样为负。

**v39 巡航降速**（`--cruise-speed 0.10`，默认 0.12，其余同 v16）：固定无目标变 `return_J1_lost`、偏航 A 变 `return_heading_guard`，也没接近通过。第 12 个方向为负——降低步速没有换来更好的航向保持。

**锚线到此关闭**，代码保留但全部默认关闭（`--tag-anchor`/`--anchor-blend`/`--anchor-deadband`），v16 基线行为不变。结论写死：这套返程控制在逐格翻转的临界区，任何单一的估计器纠正都会把失败搬到别的格；要真正打通九格，需要把航向估计与 `axis`/`lead_deg`/转向目标放在一起重新标定，而不是继续加开关。后续迭代转向语音/姿态门槛补强（报告补白名单字段与逐模式汇总、回声/加噪的配对优化）。

#### 语音门槛补强：报告加逐模式与白名单决策，两条候选改进被否

`voice_noise_check.py` 现在输出 `per_mode`（near/echo/noise12/far 各自的正例、通过、负例、误派单）、`misses`（逐条漏识别）与显式 `decision`（有误派单 → `do_not_dispatch`；有漏识别 → `keep_whitelist_no_widen`；全过 → `keep_whitelist`），并支持 `--beam`。`test_voice_report.py` 覆盖三种决策分支。

- **复现**：`output/voice_noise_v2`（beam 3）与历史 `voice_noise_v1` 完全一致：负例 16/16 零误触发、正例 10/12，`decision=keep_whitelist_no_widen`。
- **配对实验（beam 5，`output/voice_noise_v2b`）**：结果逐格相同（10/12、0/16），说明两处漏识别不是解码搜索宽度问题。
- **离线评估「命令模糊匹配兜底」**：用 `difflib` 对白名单短语做相似度兜底，阈值 0.45/0.5/0.55 时能把回声那条（转写「尋找銅色標誌」）救回，但负例误派单 **9–12/16**；阈值 0.6 仍有 9 条误派单。**否决**——这正是「不扩大派单白名单」要防的。
- **音频前端配对实验**：新增 `--frontend none|preemphasis|gate`（预加重；500 Hz 帧/20 百分位噪声底的谱减法门限）。`voice_noise_v3pre` 与 `voice_noise_v3gate` 都是 **10/12、0/16**，两处漏识别逐条不变（echo→reject、noise12→reject）。谱门限和预加重都不解决问题。
- **换模型（第一个正结果）**：本地缓存的 `faster-whisper-large-v3-turbo`（1.54 GB）跑同一矩阵（`output/voice_noise_v4turbo`）拿到 **11/12、0/16**——回声下那条「尋找銅色標誌」被正确读成红色标志，`echo` 模式 3/3；只剩 12 dB 加噪下的 `stop`（转写仍是「平均」，整句崩坏）。代价是单条解码中位时间 **8.10 s → 23.35 s**（CPU int8，约 3 倍），在 PC 端可接受、上板不可行；因此它只能作为「PC 侧更强 ASR」的候选，不能直接搬进板端默认配置。决策仍是 `keep_whitelist_no_widen`（还有 1 条漏识别，白名单不扩）。
- **turbo + 谱门限**（`output/voice_noise_v4turbogate`）：同样 11/12、0/16，同一条 `noise12/stop` 仍是「平均」。加噪那条不是前端门限能救的。
- **全量负例复验**（`--all-challenges`，把 20 条 challenge × 4 失真 = **80 条负例**全跑）：small 模型 **0/80 误派单、10/12 正例**（`output/voice_noise_v5small_all`）；`large-v3-turbo` **0/80 误派单、11/12 正例**（`output/voice_noise_v5turbo_all`）。之前只用 4 条 challenge，现在扩到全部 20 条，两个模型的负例零误触发都成立；turbo 的优势（回声那条）在更大负例集下也没有换来误派单。
- 两处漏识别的性质已定：回声下是**字面混淆**（紅→銅），12 dB 加噪下是**整句转写崩坏**（「听据」），都不是阈值/搜索宽度能解决的；要改只能改音频前端或换模型，且必须用同一套负例重新验证。



``#### 故障负例同版复核（v33，当前源码）

扰动矩阵之外的两组安全负例用当前源码重跑，结论全部保持：

- **回家故障矩阵** `python run_return_matrix.py output/v33_home --home`：`clear` 到站 S 通过（6 帧/1.000 s 确认窗、真值最大 4.16 cm、离站与巡航 570 拍对应 588 个地面帧无不匹配、末次尝试 0 步、终点 4.16 cm）；`hidden`（遮 S）**未**确认，停在 23.43 cm 处、末次尝试 0 步；`dropout`（回家深度失效）从 J1 起 0 个行走拍。三格 `passed=true`。
- **站内对准故障矩阵** `output/v33_align`：`clear` = `B_visual_arrival`（6 帧/1.000 s、真值最大 6.04 cm、转向 28.50°→28.19°、制动 held）；`hide_plate` = `B_adjust_marker_missing`；`station_depth_dropout` = `B_adjust_floor_unknown`；两条负例都没有迈步。

也就是说，这半年里新增的开关（`--tag-anchor`、`--anchor-blend`、`--anchor-deadband`、`--cruise-cap`、`--mid-turn-stop`、`--gyro-scale` 等）默认关闭时，既不影响 v16 矩阵结果，也没有破坏既有的故障负例。



#### 验收索引页：一条命令生成全部证据的静态索引

```powershell
python matrix_page.py                       # 默认读 generalization_v16 + v33_home/v33_align + 语音 v2 + 姿态决策
python matrix_page.py --matrix output/generalization_v30 --out output/page_v30
```

生成 `output/matrix_page/index.html`（离线、无外链）：扰动矩阵逐格结果与断点原因、两组故障负例、语音逐模式表与白名单决策、姿态候选的 `decision`/`hardware_approved`，并通过相对链接指回每个 `result.json`、`independent_audit.json`、`report.json` 与两份总文档。`run_demo.ps1` 末尾已自动调用它。`test_matrix_page.py` 覆盖矩阵展开、故障审计读取、语音摘要与缺文件降级四种情况（共 76 项测试）。

#### 一条命令跑完整演示

`powershell
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1
# 或指定输出根目录：-Root output/demo-20261210-2010
```

脚本按上面的 v16 配置先跑源码测试、再跑十场景任务矩阵（失败即中止），然后四格并发跑完九格矩阵，最后用 `perturbation_audit.py` 汇总并生成索引页；退出码 0 表示九格全过。九格全过之前退出码是 2，属预期。2026-12-10 20:05 实测跑通一遍：59 项测试通过，`output/demo-20261210-1955/matrix_audit.json` 为 7/9，与 v16 手工矩阵逐格一致（固定无目标、偏航 A 两格仍是航向保护）。

**十场景矩阵同版复跑（2026-12-11）**：`python scenarios_check.py --out output/acceptance_v2/scenarios` → **10/10**（target 49 步、absent 72 步、三类图像故障各 72 步、cancel 5 步等），`python acceptance_page.py --root output/acceptance_v2` 可重建该目录的静态索引页（缺语音证据时自动省略对应小节）。

v12 对照（`output/generalization_v12/east5/A/`）：在 160 拍用尽后再检查一次原角度窗口，不增加指令拍数、不覆盖姿态不稳退出；加长 A 仍返回 `adjust_turn_failed`，说明断点不在末拍漏判。`error_before_brake_deg` 的控制器直接读数在 v13 里加入，但 v13 的连续仿真在完成前中断、没有 `result.json`，不能当结论用，只保留代码与测试。

# Micro Duck · Unity 智能车赛道0

本地《智能车仿真-开源版》的 `Smart_Car_Simulation_Data/level0` 含 11 种布局。使用默认激活的赛道0、坡道2和 28 个检查点。`unity_track0_source.json` 记录读出的网格编号、Unity 世界变换和原始资产 SHA-256。坐标用米，Unity 的 `(x,z,y)` 映射到 MuJoCo `(x,y,z)`。

`unity_track0_lap.png` 的白色是 Unity 原有可见路面，橙色是坡道，蓝点是原始检查点，绿线是可追踪的仿真参考路线。路线按检查点顺序规划，并在第一个环岛增加外圈路径约束，顺序跑完约 49.42 m。坡道网格高出平地 154.8 mm，中心线上下坡峰值约 18.3° / 18.4°。mjlab 碰撞用 2 cm 高度场。用 MuJoCo 射线沿坡道路线核对过高度，相对 1 cm 采样最大误差约 4.2 mm。

## 训练和评测

下层为背部安装模型、14 路 HD1910M 和 50 Hz 策略。赛道训练从 `pla_gait_87_sim.pt` 启动，训练摩擦系数 0.22–0.45。其值是仿真设定，实物需用同一批 PLA 脚掌和目标赛道材料测量。训练及当前分段评测用已知位姿追踪参考路线，生成 `vx` 和 `wz`。相机方向控制仍处在单帧测试阶段。评测速度是成功样本按参考路线进度除以时间的中位数，起步包含在统计内。

从 `maixcam_training` 在 WSL 执行以下命令。

```bash
bash run.sh evaluate_unity_track.py pla_gait_87_sim.pt --segments-only --trials 3 --out unity_track/track0_recheck.json
bash run_unity_track.sh 35 80 corrected
bash evaluate_unity_track.sh --segments-only
```

省略 `--segments-only` 可加整圈评测。各候选策略的编号和用途见对应 JSON，`track0_evaluation_initial.json` 是首版路线历史诊断。`track0_corrected_segments.json` 是包含第一个环岛绕行约束的分段验证。最初 45 轮赛道候选在若干赛段退化，不能作为板端默认策略。

在区段测试中，平直段 3/3 通过，实走 0.282 m/s。第一环岛完整弧段 2/3 通过，成功样本 0.300 m/s。第二环岛所测弧段 3/3 通过，实走 0.308 m/s。三项均使用基线步态、摩擦 0.30、控制目标上限 0.46 m/s。坡道三种摩擦设定下为 0/21。跑到距坡道段起点约 0.8 m 时中止，几何上约为坡脚位置，距坡顶还约 0.9 m。整圈最高可用速度待 28 个检查点连续通过后统计。

## 寻线

`evaluate_track_camera.py` 从导入后的真实路面轮廓和坡面生成 160×120 灰度画面。基准相机高度 0.18 m，向下 14°，水平视场 68°，这些是待实测的假设。原 `track_vision.py` 的近端全列与双边窄带限制在此设置下导致 0/52 样本检出。`wide_track_vision.py` 在部分近端铺满画面时往前找双边，合计检出 26/52，平直段 13/13，坡道 11/13，两处环岛 0/13 和 2/13。丢线和出环选路仍需利用连续帧与环岛状态。`unity_track0_vision_wide.png` 展示了样本画面。实机相机闭环尚未验证。

跳跃另跑了三组平地，每组 6 次，详见上级目录 `mobility-jump.json`。18 次均恢复站定，有效双脚起跳 0 次。

修正环岛路线后，从通用步态以较低学习率重训 35 轮。相同测试设定下，候选的第一环岛绕行段在目标上限 0.34 m/s 时 3/3 通过，实际中位 0.280 m/s。上限 0.46 m/s 时 2/3 通过，实际 0.305 m/s。第二环岛所测弧段在上限 0.34 m/s 与 0.46 m/s 时均 3/3，实际速度分别为 0.282 与 0.286 m/s。最新候选的直道通过率仍低于通用步态，坡道依旧 0/21。详见 `track0_corrected_candidate.json`。ONNX 和 PyTorch 数值对拍最大绝对差为 2.98×10⁻⁷。

整圈基线在 μ=0.30、三个指令上限下各试 3 次。三档均 0/3，最远到第 10 个检查点，进度中位约 17.9 m。35 轮候选同样三档均 0/3，最远通过 10 个检查点。整圈记录写入 `track0_corrected_laps.json`。

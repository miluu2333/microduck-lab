# MaixCAM Duck 轮滑强化学习 v1｜DeepSeek Harness 执行单

请实际实现、运行和验收，不只返回方案。当前目录为 rl_v1。开始后先新建 STATUS.md 记录阶段与阻塞，每阶段更新。只写当前目录（包括独立 logs 和临时文件），不覆盖既有权重、上级代码、已给定的 rewards.py、test_rewards.py、course.json 或本执行单；禁止上机、串口、部署、发布、外部上传、安装依赖、改系统及读取密钥。不要运行第二个智能体。工具权限不允许时保留代码与具体报错，不提升权限。请用中文汇报。

## 接入要求
- 读 ../README.md、../probe.py、../vision.py、../moving.py 与本目录三份文件。上两级是 maixcam_training。训练源为 ../../../../12_复刻参考/microduck-replica/software/training/src/mjlab_microduck（只读），参考 tasks/microduck_velocity_swizzle_env_cfg.py、microduck_hd1910_env_cfg.py、mdp.py，及 ../../assembly_model.py、train_maixcam.py、run.sh。在 rl_v1 新建 train_roller.py、独立命令/环境适配、run_roller.sh、评估脚本及集成测试。不要拿 PLA、姿态或速度环任务冒充。WSL Ubuntu-22.04，复用 ~/venvs/microduck_rl/bin/python，PYTHONPATH 指向上述 training/src、maixcam_training 和本目录；用绝对路径解析，工作目录保持 rl_v1，日志、checkpoint 与报告各有独立子目录。串行，独占同一个 ~/.microduck-63a.lock；使用本地日志，不连云端。
- 深拷贝 Swizzle 配置。保留四个被动轮、14 个驱动，背装惯量参考 assembly_model.py 与 probe.py（训练只用 robot XML，不加重复世界地面）；检查轮子接触传感器及关节匹配。使用 1910_m6.json、FeetechBamActuatorCfg，kp_fw 5，vin_min 5.4 V，物理步 5 ms/控制步 20 ms，延迟 2–6 物理步。四轮摩擦损失与地面摩擦分开。不得无声降级为 XL330 或无轮版。61 维观测与 14 输出，头身命令先归零，动作缩放 0.8。obs[48:51]=[推进量,0,clip(wrap(目标角−实际角),±0.5)]，左正右负，弧度而非 rad/s，负推进是倒滑，不当刹车。先使用真值目标误差，视觉阶段只能用相机估算误差作为 actor 方向输入，真值仅评估和奖励。
- 用单一策略，按 course.json 六阶段混合采样，保持历史工况。训练优先打通 balance、glide、angle。每回合选择一个模式；命令与物理速度参考需有确定映射，四对初值仅起始假设，需按实测仿真更新。滑行推进按斜坡，coast 先滑再减至零并保持；减速起点记录实速 v0，参考 max(v0−a*t,0)，预算 v0²/(2a)+0.05 m，统计累计平面实际路程。主动制动未验收不得宣称学会。角度任务先直滑 2 s 再左右对称切换，多档阶跃、反向、斜坡、正弦、连续 S；不可每帧重采目标。视觉阶段参考 ../vision.py 和 ../../unity_track/wide_track_vision.py，25 Hz 采样，连续丢 3 帧撤推进；逐级验证直道、圆弧、S、Unity，未做的明确标记待做。
- 接入 rewards.reward(Batch,dt) 为单个 RewardTermCfg(weight=1.0)，必须按环境并行，逐步更新一次历史并隔离局部 reset。误差奖励用未截断真实角，discontinuity 在重置、目标阶跃或重新获线时置位；平滑参考传目标角导数，阶跃不求差分。fallen 不能包含超时。coast_path 从减速开始累计，offset 为地面米。关闭 Swizzle 原 heading_hold/tracking、对应课程和其他重复计分，禁止奖励原地刷分；保留必要限位和碰撞项，清点原课程依赖。经理只乘一次 dt；逐项记录分布检测全零或量级失衡。保留默认硬件准入 false。
- 官方 ../../../../04_预训练策略/roller.onnx 只是 Swizzle 教师，不是 PPO checkpoint。无匹配本地 .pt 时可先从零做 smoke、准备蒸馏或从零首训，记录初始化方式；不下载、不混用步行权重。禁止把旧结果充当新模型表现。

## 运行顺序与验收
1. 运行 test_rewards.py；补环境接口、角度正负和局部 reset 测试。验证关节、轮子、观测、动作、有限值、角度随运动更新，说明真实生效的奖励和原奖励差异。WSL 中只用项目已有环境。若 WSL 被拒，不绕过，继续在可用范围写完适配并做本地测试。
2. 首先 64 环境 × 5 轮 PPO smoke（含左右角度样本，强制覆盖切换，不用 2.4 s 完整评估）；显存不足可降至 32/16 并记录。确认损失有限、可读取 checkpoint、无并行训练冲突后，才可启动一次 64 环境 × 50 轮首阶段候选训练，最迟到该轮结束停止。不能声称这等于完成课程。失败先查清并限定修复，最多三次，不做无限重试。将输出路径和最后完成轮次写到 STATUS.md。
3. 独立评估脚本按 course.json gates：每工况 20 个随机初态，同条件配对，先小样验证。±15° 左右分报峰值过冲、末秒 MAE、首次进入 ±3° 并保持 0.4s 的时间，横偏 ±5 cm 回到 ±2 cm 保持 1s，报 P95 横偏、进度、丢线、跌倒和停距。先直立60s、直滑5m、实际速度0.3m/s，再测角度与视觉；未达标不自动晋级，停在当前阶段。不得将站着不动算转向成功。与 ../moving.json 的仿真条件区别要标出。交付 REPORT.md：已改路径、命令、日志、权重、测试真值、未完成项与下一步，禁止虚报。

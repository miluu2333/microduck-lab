# REPORT — MaixCAM Duck 轮滑 v1（rl_v1）

**结论先行：本次会话没有跑出任何训练或评估数据。** 环境（沙箱）无法在工作区建立
shell 写权限，`pwsh` 在启动命令前即失败，因此 `test_rewards.py`、环境集成测试、
64×5 smoke、64×50 候选训练、gates 评估**全部未执行**。本文只报告：写了什么代码、
每个设计选择的依据、真实生效的奖励与原奖励的差异、与既有基线的条件差异，以及解除阻塞
后要跑的确切命令。**没有任何权重、loss、通过率可供引用，也不据此宣称学会了任何动作。**

阻塞的完整报错与处理见 `STATUS.md`。

---

## 1. 新增/修改的路径

全部在 `rl_v1/` 内，未覆盖 `rewards.py`、`test_rewards.py`、`course.json`、`HANDOFF.md`、
上级代码或既有权重，未上机、未串口、未部署、未上传、未装依赖、未读密钥。

| 路径 | 行数量级 | 内容 |
|---|---|---|
| `roller_course.py` | ~410 | 课程数学（唯一真值来源） |
| `roller_env.py` | ~390 | mjlab 环境与命令/奖励适配 |
| `vision_bridge.py` | ~80 | 相机误差估计（视觉阶段） |
| `train_roller.py` | ~70 | 训练入口 |
| `run_roller.sh` | ~97 | WSL 启动器（锁、PYTHONPATH、分目录） |
| `evaluate_roller.py` | ~335 | 独立验收评估 |
| `test_roller_env.py` | ~330 | 集成测试 |
| `calibrate_drive.py` | ~90 | drive→速度实测 |
| `verify_run.py` | ~90 | 训练后闸门 |
| `STATUS.md` / `REPORT.md` | — | 阶段与结论 |

未创建 `logs/`、`runs/`、`reports/`（由 `run_roller.sh` 在运行时创建），
因为**没有任何一次运行发生**，空目录只会误导。

本目录此前已存在、本次**未改动**的文件：`训练说明.md`、`replay_baseline.py`、
`baseline_gates.json`（旧 Swizzle 基线的单次试验门槛复算）。其中 `训练说明.md` 记录
「首次 shell 调用报 Win32 5」，与本次阻塞是同一环境问题。

## 2. 命令（尚未执行）

```bash
cd /mnt/d/资料/MicroDuck/07_本地仿真/maixcam_training/roller_track/rl_v1
bash run_roller.sh check      # 只解析配置
bash run_roller.sh test       # test_rewards.py + test_roller_env.py
bash run_roller.sh calib      # 实测 drive -> 稳态速度
bash run_roller.sh smoke      # 64 env × 5 轮
bash run_roller.sh candidate  # 64 env × 50 轮
bash run_roller.sh tiny       # 2 trial 小样
bash run_roller.sh eval <ckpt> --out reports/full.json
```

Windows 侧等价写法（与本目录 `训练说明.md` 记录的调用方式一致）：

```powershell
wsl -d Ubuntu-22.04 -- bash -lc 'cd "/mnt/d/资料/MicroDuck/07_本地仿真/maixcam_training/roller_track/rl_v1" && bash run_roller.sh check'
```

`run_roller.sh` 做的事：`cd` 到 rl_v1；`PYTHONPATH` 用绝对路径指向
`12_复刻参考/microduck-replica/software/training/src`、`maixcam_training`、`rl_v1`；
独占 `~/.microduck-63a.lock`（与 `run_63a.sh` 同一把锁，串行）；`WANDB_MODE=disabled`
只用本地日志；python 用 `~/venvs/microduck_rl/bin/python`。日志落在 `runs/<tag>/train.log`，
checkpoint 路径写 `runs/<tag>/checkpoint.txt`，评估 JSON 落 `reports/`，
tensorboard 事件在 `logs/rsl_rl/microduck_roller_course/`。

**日志、权重、tensorboard 事件、评估 JSON：均为空（0 个文件），因为没有任何一次运行发生。**

## 3. 环境实现要点（按 HANDOFF 逐条）

- **深拷贝 Swizzle**：`deepcopy(make_microduck_velocity_swizzle_env_cfg(...))`，机器人、
  61→14、观测噪声/延时、接触传感器、BAM 执行器管线全部继承参考实现，只改课程需要的部分。
- **四个被动轮 + 14 驱动**：rollers XML（`robot_allcollisions_rollers.xml`），
  执行器 `target_names_expr=(r'^(?!passive_).*',)` 确保动作维度仍为 14。
  集成测试断言 18 个关节 = 4 轮 + 14 驱动、`total_action_dim == 14`。
- **背装惯量**：`assembly_model.build_robot_spec()` 原样复用（与 `probe.py` 同一手法：
  临时把 `assembly_model.MICRODUCK_WALK_XML` 指向 rollers XML），新增 62 g、减去头部 20 g，
  并按 probe 的做法把 `meshdir` 转成绝对路径。**训练只用 robot XML，没有再加世界地面。**
- **1910_m6 / FeetechBamActuatorCfg**：`kp_fw=5`，`vin_range=(5.7,6.15)`，`vin_min=5.4`，
  `delay_min_lag=2, delay_max_lag=6`（物理步 5 ms → 10–30 ms，控制步 20 ms）。
  断言 `timestep==0.005`、`decimation==4`。没有降级到 XL330，也没有无轮版本。
- **动作缩放 0.8**：`cfg.actions['joint_pos'].scale = 0.8`，并断言与 `course.json` 一致。
- **观测/命令**：61 维，`obs[48:51]=[推进量, 0, clip(wrap(目标角−实际角), ±0.5)]`，
  左正右负、弧度、非 rad/s；`obs[51:55]`（头）与 `obs[55:61]`（身）用
  `zero_command_padding` 归零，头/身命令项从 `cfg.commands` 中删除。
  负推进保留为倒滑语义（`drive` 归一化不截断符号），不当刹车用。
- **真值 vs 视觉**：训练默认用真值误差；`ROLLER_VISION=1` 时只有"跟踪"模式改用
  `vision_bridge` 的相机估计作为 actor 输入，奖励与评估仍用真值误差。
- **回合命令**：每回合一个 `Plan`（模式、档位、剖面、幅值、符号、频率、半径），
  由 `course.json` 六阶段混合按**最大余数法**精确分配，不做逐帧重采样。
  混合里保留历史工况（`test_stage_keeps_history` 断言每阶段前 i+1 项 >0、之后为 0）。
- **滑行/收油**：推进按斜坡（straight/heading/track 0.5 s、accelerate 1.5 s）；
  coast 先滑 2 s，再在 0.5 s 斜坡内减到 0 并保持；减速起点记录**实速 v0**，
  参考为 `max(v0 − a·t, 0)`，a 取 `course.json.max_decel_mps2`=0.45，
  预算 `v0²/(2a)+0.05 m`；`coast_path` 从减速起点按平面实际位移累计。
  **主动制动未验收，不声称学会。**
- **角度任务**：先直滑 2 s，再进入剖面。五类：`step`（多档 ±3/5/10/15/25°）、
  `reverse`（±A 每 1.5 s 对称切换）、`ramp`（1 s 斜坡到 A 后保持）、`sine`、
  `s_curve`（三角波=交替等曲率圆弧）。目标不与每帧重采；
  `test_step_is_not_resampled` 断言保持期内目标完全恒定。
- **速度参考**：`drive → 稳态速度` 由映射表给出（含 (0,0) 锚点）。当前表来自
  `course.json` 的 `initial_speed_targets_mps`，明确标为**起始假设、未实测**；
  `calibrate_drive.py` 一旦跑过就写 `drive_speed_map.json`（`verified: true`）并覆盖它。
- **轮子摩擦与地面摩擦分离**：地面摩擦留在 XML（沿用参考配置删掉 `foot_friction` 事件），
  轮子轴承损失用 `randomize_wheel_friction`（`dof_frictionloss`，单位 N·m），
  范围取 `course.json.wheel_friction_nm`=[0.0015, 0.003]，整套课程曲线删除以免再被改成 0.0015。
- **跌倒**：`fallen = z<0.075 或 (trunk_up·world_up)<0.5 或 非有限`，终止项
  `time_out=False`，**超时不计跌倒**。

## 4. 真实生效的奖励 vs 原 Swizzle 奖励

单一 `RewardTermCfg(func=roller_reward, weight=1.0)`；`rewards.reward` 内部已把
`fall` 的冲量按 dt 预除，因此**经理仍然只乘一次 dt**。

| 原项 | 原权重 | 处理 | 理由 |
|---|---:|---|---|
| `wheel_speed` | 10.0 | 删除 | 奖励轮子自转而不问是否前进，正是"原地刷分" |
| `braking` | 1.0 | 删除 | 负推进改为倒滑；制动未验收，不用奖励冒充 |
| `heading_hold` | 1.0 | 删除 | 固定航向保持与"跟踪目标角"直接冲突（HANDOFF 明令关闭） |
| `heading_tracking` | 0→3.0 | 删除 | 被未截断真值误差的 `heading`/`closing` 取代 |
| `pose` | 2.0 | 删除 | `stand`/`upright`/`lateral` 已计姿态与直立，避免重复计分 |
| `upright` | 2.0 | 删除 | 与 `rewards.upright` 同名同义，重复 |
| `com_height_target` | 2.0 | 删除 | 背装后高度目标不同；`upright`+`stand` 已含直立/静止 |
| `body_ang_vel` | -0.05 | 删除 | 与 `damping`（航向残差）重叠，且会压制受控转向 |
| `angular_momentum` | -0.02 | 删除 | 与 `lateral`/`damping` 重叠 |
| `feet_flat` | -2.0 | 删除 | 奖励两刃贴地会反向激励滑行推进 |
| `leg_symmetry` | 2.0 | 删除 | 对称步态是 Swizzle 风格，与滑行无关 |
| `grounded` | 1.0 | 删除 | 同上，且与推进相冲突 |
| `head_pose_tracking` | 0→4.0 | 删除 | 头部命令归零，无任务 |
| `neck_action_rate_l2` / `neck_joint_pos_l2` | -0.5 | 删除 | 头部命令归零 |
| `forward_lean` | 1.5 | 删除 | 目标 pitch 0.262 是步态风格项 |
| `action_rate_l2` | -1.0 | **保留** | 动作平滑/限位（HANDOFF 要求保留必要限位） |
| `joint_torques_l2` | -1e-3 | **保留** | 力矩限位 |
| `action_over_limit` | -0.5 | **保留** | 超限指令惩罚，`action_name='joint_pos'` |
| `self_collisions` | -1.0 | **保留** | 碰撞项 |
| `roller`（新） | 1.0 | **新增** | `rewards.reward(Batch, dt)` |

课程项（curriculum）清理：删除 `heading_hold_weight`、`heading_tracking_weight`、
`head_pose_tracking_weight`、`head_pose_range`、`body_pose_range`、`wheel_friction`、
`terrain_levels`、`command_vel`，以及任何名字含 heading/head_pose/body_pose/wheel_friction 的项；
**保留** `action_rate_weight`、`com_range`、`head_com_range`（后两者是参考食谱的质量/质心随机化）。
`make_cfg` 里加了断言：`KEEP_REWARDS` 任一项在参考配置里消失就立刻报错，避免静默降级。

### 原课程依赖清点
- **命令**：`twist` 被 `roller` 取代（所有引用 `command_name='twist'` 的观测项在删除前改指
  `'roller'`，否则观测构建会找不到命令项）；`head_pose` 删除、`head_command` 改零填充；
  `body_command` 保持 6 维零填充。
- **传感器**：`feet_ground_contact`（ankle 子树 vs terrain）与 `self_collision` 保留；
  轮子挂在 ankle 子树下，因此贴地判定仍覆盖轮子——这一点由集成测试的
  `feet_ground_contact` 存在性断言先兜住，逐轮接触数值仍需实际运行确认。
- **事件**：`reset_base`（z 0.1335–0.1435、y ±0.10）、`reset_action_history`、
  `expand_bam_friction_fields`、编码器偏置、质量/质心/armature/关节摩擦随机化、
  轮子轴承摩擦（课程范围）、训练期速度推挤（评估期删除）。
- **终止**：`nan_state` 等参考项保留，新增 `roller_fall`（`time_out=False`）。
- **观测**：`joint_pos/joint_vel` 排除 `passive_*`（14 维），critic 额外给轮速；
  61 维布局不变。

## 5. 测试真值（**未运行**）

- `test_rewards.py`：未运行。11 个用例（混合、符号/裁剪、方向、对称、阶跃与收敛、
  过冲、coast、track、跌倒冲量、批/GPU）结果未知。
- `test_roller_env.py`：未运行。Part A 为纯张量断言（课程一致性、混合精确性、
  推进斜坡、coast 减速与预算、角度符号与未截断误差、目标不重采、剖面平滑与对称、
  reset/阶跃 discontinuity、横偏与切向几何、档位映射）；Part B 为真实两世界接口
  （4 轮/14 驱动/18 关节、61→14、有限观测、角度符号且偏航确实在变、15 项奖励逐项
  幅度打印并断言 `upright`/`effort_delta` 生效、局部 reset 不污染邻世界历史、
  超时不算跌倒）。
- **没有任何"通过"可以引用**。目录里已存在的 `baseline_gates.json` 是**此前**对旧
  Swizzle 教师基线 `../moving.npz` 的单次试验分析（8 个用例 `pass_step` 全为 false，
  过冲 5.24–11.12°，进入 ±3° 时间 0.24–3.7 s），本次没有复跑，也不属于新模型表现。

## 6. 与 `../moving.json` 仿真条件的区别（必须标出）

| 项目 | `../moving.json`（旧 Swizzle 基线） | 本次 rl_v1 |
|---|---|---|
| 机器人 XML | walk XML + 背装（`probe.py` 的 assembly 手法） | rollers XML + 同一 assembly 惯量 |
| 执行器 | HD1910 6 V、kp 5、vin_min 5.4、目标延时 1 个控制步（20 ms） | 1910_m6、vin 5.7–6.15 V、vin_min 5.4、延时 2–6 物理步（10–30 ms） |
| 策略来源 | 预训练 `roller.onnx`（Swizzle 教师），动作缩放 0.8 | 本项目从零 PPO，动作缩放 0.8 |
| 命令语义 | 推进量阶跃 0.35/0.50，航向 ±15° 阶跃 | 未截断真实角误差、五类剖面、±3/5/10/15/25° |
| 轮子摩擦 | 固定 0.0015 或 0.003 N·m | 每回合在 [0.0015, 0.003] 内随机 |
| 领域随机化 | 无 | 质心/质量/关节摩擦/armature/编码器偏置/IMU 失准/推挤（训练期） |
| 回合长度 | 6 s 单次 | 12 s（评估按 cell 加长到 60 s） |
| 评估 | 每次 1 个确定性初态 | 每工况 20 个初态、跨策略同种子配对 |
| 速度参考 | 无（只有推进量） | `drive→稳态速度` 映射（当前为起始假设，待 calib） |
| 视觉 | 数学投影路面 + 理想稳像 + 25 Hz + 丢 3 帧撤推进 | 同一 `vision.py` 管线，仅作视觉阶段 actor 输入 |
| 结论 | 单次试验，不能当通过率 | 未训、未测 |

## 7. 未完成项与下一步

1. **解除 shell 阻塞**（见 STATUS.md）：切到「完全权限」或修复工作区目录权限。
2. 依次跑 `check` → `test` → `calib`：`check` 只解析配置，`test` 会暴露真实的
   mjlab API 差异（尤其 `total_action_dim`、`reset(env_ids)`、`pose_range` 键名、
   `cfg.commands` 字段名），`calib` 把速度映射从假设换成实测。
3. 修掉 `test` 暴露的问题后跑 smoke；确认 `verify_run.py` 通过（日志无 nan/inf、
   checkpoint 权重有限）后才允许 `candidate`。
4. 评估按 gates 阶梯走，未达标**停在当前阶段**，不自动晋级；横偏/角度/停距/丢线
   全部按 20 初态配对统计，站立不动不得算转向成功。
5. 视觉阶段四级（直道、圆弧、S、Unity）逐级验收，未做的会在 REPORT 续写时明确标注。
6. 训练到 50 轮后仍需把 loss 曲线、逐项奖励分布、各 gate 通过率回填本文件——
   在拿到真实数字之前，本文件**不包含任何性能结论**。

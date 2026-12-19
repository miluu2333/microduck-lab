# REVIEW2 — 512/1024 世界热路径审查与 fast_gait 等价实现

状态：**代码已改完，未运行**（本会话无 shell），不报任何实测耗时/数值；
主控执行 `test_fast_gait.py` 后才能确认对拍结果。

## 1. 实际修改

| 文件 | 类型 | 内容 |
| --- | --- | --- |
| `team/gait/ACK2.md` | 新建 | 接单、任务理解、约束、先声明的风险 |
| `team/gait/fast_gait.py` | 新建 | 纯张量、零同步、无逐环境循环的等价实现；含 `gait_reward/gait_breakdown/gait_eval/contributions/rolling_speed/wheel_layout/active_terms/term_peaks/reset_state/describe` |
| `team/gait/test_fast_gait.py` | 新建 | 常量一致、180 步随机 + 60 步极端对拍、方向/单位、四轮、相机、无同步/无循环源码守卫、1024 世界形状 |
| `team/gait/gait.py` | 最小修改 | 只重写 `_tag()`：不再对 CUDA `episode_length_buf` 调 `.tolist()`，也不对 tensor 计步器调 `int()`；其余奖励语义未动 |
| `team/gait/REVIEW2.md` | 新建 | 本文件 |

`fast_gait.py` 的公开签名与 `gait.py` 一致，`roller_env.py` 集成时把
`gait_shaping` 换成 `fast_gait` 即可，不需要改调用方式。

## 2. 热路径同步审查

| 位置 | 风险 | 处理 |
| --- | --- | --- |
| `gait._tag` 的 `buf.reshape(-1).tolist()` | `episode_length_buf` 在 CUDA 上时，每个 reward step 强制一次 device→host 同步 | 只在 `buf.device.type == "cpu"` 时用；GPU 上直接退回 per-call tag（不缓存） |
| `gait._tag` 的 `int(counter)` | 若 `common_step_counter` 是 tensor，`int()` 同样同步 | 先 `not torch.is_tensor(counter)` 再转换 |
| `fast_gait._tag` | — | 只认 `type(counter) is int`，否则返回 `None`；函数体内没有任何张量转换 |
| `fast_gait` 逐步函数 | — | `_update/_terms/_filters/_rolling/_support/_snapshot` 中无 `.item/.tolist/.cpu/.numpy/bool(/int(`；测试用 `inspect.getsource` 守卫 |

真实 mjlab 的 `common_step_counter` 是 Python int（参考 `mdp.py` 里的
`env.common_step_counter > stage["step"]`），因此两模块在训练步内都是零同步。
`_prepare()` 每步只做 `numel()` 这类 metadata 读取，不触发同步。

## 3. 奖励空转审查

* **零权重项**：`fallen` 权重 0，`fast_gait._total()` 跳过零权重项，不再做无意义的
  `0 * tensor` 折叠；breakdown 仍保留该键供观测。
* **同一步重复计算**：`_snapshot()` 把 `(total, parts)` 一起缓存在
  `common_step_counter` 上；`gait_reward` 之后调 `gait_breakdown` 直接复用，
  不会二次加权、也不会二次推进滤波器。
* **滤波器和接触计时**：每步只更新一次；局部 reset 只重置对应 world。
* **kernel 精简**：去掉 2 处 `torch.stack`（左右侧改成标量加权和）；`shake/camera/
  motion/bounce` 用平方判据 `_sat2` 免掉 `sqrt` 后再平方；接触力用平方阈值免 `sqrt`。
* **无逐环境循环**：`_update/_terms/_rolling/_filters` 源码中没有 ` for `；
  只有 `_total` 对 8 个奖励项做 Python 循环（项数固定，与 N 无关）。
* **可观测性**：`active_terms()` 返回 8 个非零权重项；`term_peaks(parts)` 返回各项
  峰值（0 维张量，何时同步由调用方决定）。测试里 glide/push/slip/airborne/bounce/
  chatter/shake/camera 都被实际推到非零，防止某一路被写死成 0 而“空转”。

## 4. 方向与角速度单位（已用源码核对）

* `joint_vel` 是 MuJoCo hinge 的 **rad/s**；滚动线速度 `v_roll = omega * 0.0175` m/s。
  `test_rolling_speed_is_rad_per_second_times_radius` 直接断言
  `0.3 m/s ↔ omega = 17.142857 rad/s`，防止把 deg/s 或 rpm 当成 rad/s。
* 四个被动轮 `passive_LF/LR/RF/RR_wheel` 正转=前进（参考 `mdp.py` 的
  `wheel_speed_reward`/`wheel_glide_reward` 与 roller XML）。`WHEEL_SIGNS=(1,1,1,1)`，
  按 LF/LR/RF/RR 顺序；实机若某轮反向，只改这一处，但同时要同步 `gait.py`
  才保持对拍（这是有意保留的单点开关）。
* 左组 = LF+LR，右组 = RF+RR；`rolling_speed()` 可直接查四轮/左右组的 m/s。
* 接触槽 0=左、1=右（`ankle_l_v1|ankle_r_v1` 子树，每槽净掉同侧两条轮胎）：
  两槽都有受力 = 四轮支撑（`support_q=1.0`）；单槽 = 换重心（0.6，不判腾空）；
  两槽同时离地超过 60 ms 才罚 `airborne`。
* 相机抖动项保留：neck/head 四个关节速度的高通残差，权重 -1.0。

## 5. 数值对拍设计

* 同一个 `test_gait.Rig` fake env（同一批传感器/关节张量），每步先
  `gait.gait_eval()` 再 `fast_gait.gait_eval()`，比较全部 9 项与总奖励。
* 容差：分项 `atol=2e-6, rtol=1e-5`；总奖励 `atol=3e-6`。
* 场景 1（180 步）：随机 vx/轮速/支撑/垂向速度/横滚俯仰/头部抖动/腿速/推进/
  brake/fallen，含 25 步双腾空、20 步单侧换重心、3 次局部 reset、1 次 NaN。
* 场景 2（60 步）：5 m/s、±8 rad/s、双腾空、单支撑、头 10 rad/s 等饱和值。
* 场景 3：自定义权重（部分覆盖）下 `gait_reward` 一致。
* 场景 4（60 步）：无 `feet_ground_contact` 时的高度回退路径，含单环境跳高。
* 数学上逐项等价；残差只来自 `sqrt` 后再平方 vs 平方判据、以及左右加权求和顺序，
  量级 ~1e-7。
* **未执行**：本会话无 shell，不能声称已通过；命令如下。

## 6. 复现命令

```bash
python -m unittest team.gait.test_fast_gait -v
python -m unittest team.gait.test_gait -v
python team/gait/test_fast_gait.py
python -c "import sys; sys.path.insert(0,'team/gait'); import fast_gait; print(fast_gait.describe())"
```

## 7. 剩余风险

1. **没有 512/1024 世界实测耗时/显存**；只能给结构性结论（去同步、去重算、少 kernel）。
   采样慢如果主要来自 env.step/观测噪声/视觉，本改动收益有限。
2. 零同步缓存依赖 int `common_step_counter`。若是 tensor 计数，`fast_gait` 关闭缓存
   （宁可不缓存也不同步），此时日志必须用一次 `gait_eval`，不能 reward+breakdown 各调一次。
3. `WHEEL_SIGNS` 与 `gait.py` 的一致性由人维护；改一边不对拍。
4. `fast_gait` 要求恰好 4 个 passive wheel；不满足会抛 `ValueError`
   （`gait.py` 会退化为无轮判据，不抛）。
5. 对拍在 CPU fake env 上准备；CUDA kernel 的实际浮点顺序可能让残差略大，
   容差已按 1e-6 量级留出。
6. 本模块只塑形，不改 2 m/s 目标；`course.json` 参考速度仍是 0.1–0.4 m/s。
7. 未改 `roller_env.py`（由主控集成）；也没有改动 `test_gait.py` 的既有断言。

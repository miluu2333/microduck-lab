# 深度视觉建图（PC 端）

MaixCAM Pro + ToF100（100×100 深度）+ 板载 IMU 的**电脑端**视觉管线：
稳像 → 深度里程计 → 2D 占据栅格 / 3D 点云 → 规则 / VLM / VLN 三档导航对照。

> 硬件还没上电，所以这一版是**离线可复现**的：合成场景（带真值位姿和真值平面图）
> 和"假板端"走真实协议推流，两条路都能把整条链路跑通。相机一上电，
> 把 `tools/fake_board.py` 换成 `tools/board_app.py` 即可，PC 端一行不改。

## 30 秒上手

**第一次来先看 [`docs/从零跑通.md`](docs/从零跑通.md)**——三步、10 分钟，
里面的命令都在**干净虚拟环境**里验证过（只装 `requirements.txt`，15 项测试 + 全链路验收全过）。

```powershell
cd 14_深度视觉建图
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python tools\run_tests.py          # 15 项，约 23 秒
.venv\Scripts\python tools\run_all.py --frames 1350   # 全链路验收，约 6 分钟，7/7
```

想直接看效果（不跑验收）：

```powershell
.venv\Scripts\python tools\run_synthetic.py --frames 600 --out out\demo
```

产出 `out/demo/`：`compare.mp4`（原始 / 稳像 / 深度三格并排）、`map2d.png`、
`cloud.ply`、`traj.png`、`metrics.json`、`report.md`。

实时链路（不需要相机，验证传输层）：

```powershell
# 终端 1：假板端
.venv\Scripts\python tools\fake_board.py --port 8770 --loop
# 终端 2：PC 端接流
.venv\Scripts\python tools\run_live.py --host 127.0.0.1 --port 8770 `
    --depth-fov 62 48.3 --bounds -1 -3 7 3 --frames 300
```

真机：板端跑 `tools/board_app.py`，PC 端同一条 `run_live.py` 命令，把 `--host` 换成相机 IP。

## 目录

| 路径 | 作用 |
|---|---|
| `duckvis/types.py` | 内参 / 位姿 / 帧；相机坐标系约定 |
| `duckvis/sim.py` | 合成场景（光线投射）、步态抖动模型 |
| `duckvis/sources.py` | 三种数据源：合成 / 回放 / 实时；录制器 |
| `duckvis/proto.py` | 板端↔PC 的二进制帧协议（纯标准库） |
| `duckvis/depth.py` | 深度 → 点云 + 法向（网格差分） |
| `duckvis/icp.py` | 点到面 ICP + 陀螺/运动学先验 + 2D 互相关粗配准 |
| `duckvis/stabilize.py` | IMU 互补滤波 + 姿态低通 + 旋转单应稳像 |
| `duckvis/map2d.py` | log-odds 占据栅格 + 真值对比评估 |
| `duckvis/map3d.py` | 体素点云 + PLY 导出 |
| `duckvis/metrics.py` | ATE、抖动、像素残差、耗时 |
| `duckvis/nav.py` | 规则 / VLM / VLN 三档策略 |
| `duckvis/pipeline.py` | 总装（含实验性回环，默认关） |
| `tools/` | 七个入口脚本 + 板端 app + 测试 |
| `docs/` | [从零跑通](docs/从零跑通.md) · [架构](docs/架构.md) · [协议](docs/协议.md) · [鲁棒性](docs/鲁棒性.md) · [上机核对清单](docs/上机核对清单.md) |
| `configs/` | 实机只需改这里三个数 |

## 入口脚本

| 脚本 | 干什么 |
|---|---|
| `run_synthetic.py` | 合成场景跑整环，出视频/地图/指标 |
| `record.py` → `run_replay.py` | 录成 `.npz` 再回放，**同一段数据反复调参**（不用重跑仿真、不用相机） |
| `fake_board.py` → `run_live.py` | 假板端走真实协议推流，验证传输层；真机换成 `board_app.py` |
| `sweep.py` | 多随机种子 / 抖动开关 / 增稳系数扫描，出表格看**趋势和离散度** |
| `robustness.py` | 降级鲁棒性：丢点 / 噪声 / 量程 / 模糊，量衰减曲线 |
| `velocity_sensitivity.py` | 底盘速度的噪声/延迟敏感性（检验强先验在真机还成不成立） |
| `diagnose.py` | 读 `metrics.json` 告诉你**哪里坏了、怎么查**（真机上第一件事跑它） |
| `mock_vlm_server.py` | 本地 OpenAI 兼容假服务，把 VLM 的 **HTTP 客户端**这一层也测到 |
| `run_all.py` | **全链路验收**：一条命令跑完五项，出门槛即非零退出（可当 CI） |
| `run_tests.py` | 15 项回归测试，27 秒跑完，改完先过它 |

```powershell
.venv\Scripts\python tools\record.py --frames 600 --out out\rec.npz
.venv\Scripts\python tools\run_replay.py --file out\rec.npz --alpha-rot 0.05
.venv\Scripts\python tools\sweep.py --quick
.venv\Scripts\python tools\run_tests.py
```

## 现在跑出来的数字

合成场景：6×5 m 房间 + 中央岛，绕一圈 14 m，0.15 m/s，15 fps，100×100 深度带
4 mm + 0.5% 噪声，1.8 Hz 步态抖动（偏航 2.4°、俯仰 3.0°、横滚 2.6°、起伏 9 mm）。

| 项 | 单圈（1350 帧 / 19 m） | 两圈（2800 帧 / 39.5 m） |
|---|---|---|
| 稳像（角抖动） | 59 → **12.9 °/s** | 59 → 13.4 °/s |
| 稳像（像素残差） | 14.6 → **3.9 px** | 14.6 → 4.0 px |
| 轨迹 RMSE | **4.3 cm**（0.23%），末端 2.9 cm | **4.6 cm**（0.12%），末端 2.6 cm |
| 2D 检出 / 误检 | 89% / 18% | 90% / **8%** |
| 2D 平均偏差 | **1.3 cm** | 1.5 cm |
| 3D 点云 | 32 万体素 | 36 万体素 |
| 单帧耗时 | 50–70 ms | 55–80 ms |

**两圈比单圈更干净**（误检 18% → 8%）：回到走过的地方时，log-odds 会把单次命中留下的
毛刺刷掉。这也说明"多跑一会儿"比"调参数"更能提升建图质量。

原始数据见 `out/accept/synthetic/metrics.json` 与 `out/long_base/metrics.json`。

## 降级鲁棒性（实机会遇到，仿真默认没有）

完整分析见 [`docs/鲁棒性.md`](docs/鲁棒性.md)：六种失效模式各自的**现象 → 原因 → 处置**，
以及 `tools/diagnose.py` 对应的自动诊断条目。

`tools/robustness.py` 在传感器数据上加退化（**不动真值位姿**），420 帧 / seed 3：

| 退化 | 深度有效 | ATE | 丢帧 | 说明 |
|---|---:|---:|---:|---|
| 无退化 | 100% | **2.1 cm** | 0 | 基线 |
| 深度丢点 30% / 50% / 70% | 70/50/30% | 4.4 / 3.1 / 8.4 cm | 0 | 黑衣服、反光面 |
| 额外噪声 +15 / 30 / 60 mm | 100% | 5.9 / 14.3 / 23.9 cm | 0 | 弱回波、强光 |
| 量程截断 3.5 / 2.5 / 1.5 m | 66/56/24% | **17.1 / 23.6 / 42.5 cm** | 4/9/22 | 最致命，见下 |
| 运动模糊 3 / 7 / 13 px | 100% | 2.1 cm 不变 | 0 | 建图只用几何 |
| 四者叠加 | 39% | **15.3 cm** | 0 | 极端组合 |

三条结论：

- **丢点几乎不伤**（70% 丢点仍 3.5 cm）。这是修出来的：原来 30% 丢点就崩
  （161/300 帧丢失、ATE 1.26 m）——法向计算把"邻居缺失"当成了"深度跳变"，
  顺手把缺失旁边的好点也扔了。现在先补洞再差分、跳变只在两侧都有效时判定。
- **量程是短板，靠底盘速度救**：只剩近距离几何时前进方向不可观测。协议 v2 加了
  机体速度（12 字节），PC 端在点云稀疏（<700 点）时把前进方向权重从 0.03 提到 1.0。
  量程 3.5/2.5/1.5 m：**32 → 17 cm**、**59 → 24 cm**、**89 → 42 cm**，
  四者叠加 **37 → 15 cm**，而未退化的基线一点没变。
- 运动模糊对建图零影响，但会让规则/VLM 那一档的输入变糊——那是另一条链路的指标。

**底盘速度不准会怎样**（`tools/velocity_sensitivity.py`）——上一轮的强先验靠的是速度，
真机上这个速度会抖、会晚：

| 速度噪声 | 延迟 | 量程 | ATE |
|---:|---:|---:|---:|
| 0–0.10 m/s（含 2 帧延迟） | 0–2 帧 | 正常 | **2.0 cm 不变** |
| 0.05 m/s | 2 帧 | 2.5 m | **14.0 cm** |

两件事被验证了：① 先验只在几何不足时生效，所以速度再差也**不影响正常工况**；
② 退化时即使速度有 0.05 m/s 噪声（指令速度的 33%）+ 2 帧延迟，2.5 m 量程仍稳在 14 cm。

**多随机种子复核**（每组 400 帧，`tools/sweep.py --seeds 3`，`out/sweep_seeds/`）：

| 条件 | ATE RMSE | 角抖动 | 像素残差 |
|---|---|---|---|
| 抖动开（3 个种子） | **2.1 ± 0.2 cm** | 58.2 → **9.3 °/s** | 14.5 → **3.36 px** |
| 抖动关（对照） | 1.3–3.4 cm | 15.5 → 7.7 °/s | 1.41 → 1.17 px |

"抖动关"那行还剩 15.5 °/s，那是**拐弯**（真实运动），不是抖动——稳像只去高频晃动，
所以残差只降了 50%；开着步态抖动时才是它该干的活（降 84%）。

**实时链路时延**（假板端 15 fps 连续推流，`run_live.py` 的 `live` 字段）：
PC 端"收到解码 → 出结果" **P50 78 ms / P95 109 ms**，队列等待 0，丢帧 0。
超过 `--max-lag-ms` 的帧会被直接丢掉，宁缺一帧不拿旧画面。
注意这个数**不含网络与板端编码**，要测全程得先在板端打时间戳做时钟对齐。

**处理不过来时**（假板端 40 fps，处理 64 ms/帧）：

| | 15 fps | 40 fps（超载） |
|---|---|---|
| 缓冲跳帧 | 偶尔 | 每 10 帧约 1 帧 |
| 稳像后角抖动 | 6.5 °/s | **6.6 °/s** |
| 帧间像素残差 | 4.5 px | **2.1 px** |
| PC 端时延 P50 | 78 ms | **63 ms** |

跳帧策略是"只保留最新帧"，而且**只在缓冲里确实积压了整帧时才跳**——只要 socket
可读就跳会让 15 fps 的流被处理成 7.5 fps、帧间隔变 133 ms，稳像残差反而从 3.3 涨到 5.1 px。
平滑器也改成按秒算时间常数（`alpha(dt)=1-exp(-dt/τ)`），否则跳帧时时间常数跟着抖。

**断线续采**（拔掉板端 5 秒再插回，实测 `out/live_reconnect/`）：

- PC 端自动重连（0.5 s 退避、最多 60 次），**地图不清空、位姿不跳**；
- 重连后的第一帧打 `discontinuity` 标记，不参与 IMU 积分也不做 ICP 增量
  （否则会拿一个 5 秒的时间差算出一个巨大的位移）；
- 板端发送失败后**不阻塞取图**，每秒重试一次连接，期间继续本地拍、本地显示；
- 结果：240 帧全收、`reconnects=1`、`lost_frames=9`、稳像仍 53 → 8.3 °/s，
  点云 70 万体素不断裂。

```powershell
.venv\Scripts\python tools\run_live.py --host <IP> --config configs\duckvision.json `
    --record out\session.npz      # 顺手落盘，事后可用 run_replay 复现
```

## 三档导航对照

```powershell
.venv\Scripts\python tools\run_nav.py --frames 400 --target red --out out\nav
```

同一批画面逐帧跑 `rule` / `vlm(mock)` / `vln`，输出 `nav_compare.json`
（一致率、每档耗时均值/P95、前进比例）和带检测框的证据帧。

`vlm` 默认是 **mock**（用规则结果伪装，只为压时延预算和测接口）；接真模型：

```powershell
$env:VLM_BASE_URL="https://api.openai.com/v1"; $env:VLM_API_KEY="CONFIGURE_LOCALLY"; $env:VLM_MODEL="gpt-4o-mini"
```

**HTTP 这一层已经跑通**：`tools/mock_vlm_server.py` 是一个本地 OpenAI 兼容服务，
`run_nav.py --serve-vlm` 会走**真实的 HTTP 客户端**（请求体、base64 图片、鉴权头、
超时、解析、限幅全部经过），实测往返 5.9 ms（P95 15.7 ms）。
它还能切到 `garbage` / `error` 两种坏响应，验证兜底确实输出"停"而不是抛异常。

```powershell
.venv\Scripts\python tools\run_nav.py --frames 120 --serve-vlm --vlm-mode ok
```

> 注意：mock 服务端对任何画面都返回同一个答案，所以"三档一致率"在这种模式下没有意义
> ——它验证的是**管道通不通**，不是模型聪明不聪明。`nav_compare.json` 里的
> `vlm_backend` 字段会写明这次是 `vlm(mock)` 还是 `vlm(http:ok)`。

## 硬件怎么接

**完整步骤见 [`docs/上机核对清单.md`](docs/上机核对清单.md)**（每步都有命令、通过标准、失败对照表）。
摘要：

1. 先把 `configs/duckvision.json` 里三个数填对：ToF 视场角（水平/垂直）、相机离地高度、yaw 安装偏角；
2. 板端 `board_app.py`：`python /root/board_app.py --host <PC IP> --port 8770`；
3. PC 端：`run_live.py --host <相机 IP> --config configs/duckvision.json`；
4. **两颗镜头要各自标定**：ToF 和 RGB 视场角不同，填错了整套点云会被拉伸
   （第一版把 4:3 的垂直视场当成 62°，天花板点算高 10%）。

> 上机前值得先看的历史结论：ToF100 例程用的 A8/A9 + B18–B21 在 MaixCAM Pro 上
> **没有引出**，之前的探针只拿到 `empty matrix` 和 `tof Head[ff ff] is missmatch`
> —— 即 SPI 上根本没有器件应答。这一步要自接线并逐根验通断，别指望开箱即用。

网络建议走电脑热点（`192.168.137.x`）：校园网/路由器常带客户端隔离，PC 收不到板子的包。

## 已知限制

按"会不会咬人"排序，每条都标了实测依据。

**① 几何不足时靠速度先验，速度错了就跟着错**
只剩近距离几何（量程被截断）或长直走廊时，前进方向在点到面残差里不可观测。
现在用底盘上报的机体速度兜底（协议 v2），量程 2.5 m 下 ATE 24 cm；
但**如果底盘速度本身偏 >50%**（严重打滑、被推着走），这套兜底会把错误速度积分进地图。
实测 0.05 m/s 噪声 + 2 帧延迟仍在 14 cm 以内，更差的情况没测。

**② 旋转只信 IMU**
片状视场下让 ICP 解旋转会把偏航转飞（实测出现过 87° 翻转），所以旋转锁给陀螺。
代价：**偏航漂移完全由陀螺零偏决定**，没有对陀螺做零偏估计。
40 m / 90 s 的跑动里没看出问题，更长的轨迹需要补这块。

**③ 没有回环检测（有实现，但测完决定默认关）**
`Pipeline` 里有完整实现（关键帧 → 路径长度门限 → 2D 互相关粗配准 → ICP 精修 →
稀疏最小二乘位姿图），但实测**在这个精度水平上帮倒忙**：

| 方案 | 两圈 40 m ATE | 2D 误检 |
|---|---|---|
| 不启用（默认） | **4.6 cm** | **8%** |
| 顺序 ramp 修正 | 127 cm | 84% |
| 稀疏位姿图 | 8.1 cm | 52% |
| 位姿图 + 15 cm 门限（现版本） | **4.6 cm**（不动地图） | 8% |

原因不是实现烂，是**约束自身的噪声（每条边 1–3 cm）已经大于它要修的误差**。
等真机上漂移到分米级（滑移、长走廊、打滑）再启用，门限保证只有那时才动地图。

**④ 合成场景比真实友好**
墙面纹理是程序生成的、光照理想、没有动态物体（人、宠物）。真实数据上：
特征更糊、ToF 对黑/反光面确实会掉点（我们模拟了）、会有运动物体污染点云（没模拟）。

**⑤ 只有前向视野**
单个 100×100 ToF（60° 左右），看不到身后和侧面。地图里"没探到"和"没有东西"
在 2D 栅格里都是 unknown——导航决策不能把 unknown 当 free。

**⑥ 板端尚未上机**
`board_app.py` 与协议在 PC 上做过**逐字节对拍**（`--selftest`）、假板端跑通了整条 TCP 链路，
但**没在真 MaixCAM 上跑过**。已知风险：ToF100 例程用的 A8/A9 + B18–B21 在 Pro 上没引出、
板载 IMU 轴向未核对、Wi-Fi 抖动未实测。

**⑦ VLM 那一档是 mock**
`nav.py` 里有真实的 OpenAI 兼容客户端（HTTP 层已用本地 mock 服务验证过，往返 5.9 ms），
但没有接真模型，"哪档更聪明"这件事没有结论——只有接口和兜底是验证过的。

## 下一步

按"能解锁什么"排序：

1. **上机**（`docs/上机核对清单.md` 七步）——这是唯一能解锁真实结论的一步；
2. **真实数据重测鲁棒性**——现在所有退化曲线都是合成的，真机上重跑一遍 `robustness.py`；
3. **接真 VLM 端点**，把三档对照从"接口验证"变成"能力对比"；
4. **陀螺零偏估计**——跑十几分钟以上才需要，现在 90 秒看不出；
5. **稳像加平移补偿**——现在只补旋转，鸭子起伏 9 mm 的平移分量还在画面里；
6. **回环**——等真机漂移到分米级再启用，现在启用是负收益。


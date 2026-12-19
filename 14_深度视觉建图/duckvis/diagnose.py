"""把指标翻译成"哪里坏了、怎么查"。

真机上跑完一段，最想知道的是"这堆数字说明什么"。这里把三轮鲁棒性实验里
确认过的因果链固化下来：给一份 metrics.json，输出按严重度排序的诊断条目。

每条格式：现象 → 大概率原因 → 怎么查 / 怎么办。
阈值都来自实测（见 docs/鲁棒性.md），不是拍脑袋。
"""

from __future__ import annotations

from dataclasses import dataclass

# 严重度
INFO, WARN, CRIT = "提示", "警告", "严重"


@dataclass
class Finding:
    level: str
    symptom: str      # 现象（数字）
    cause: str        # 大概率原因
    action: str       # 怎么查/怎么办


def diagnose(m: dict, cfg: dict | None = None) -> list[Finding]:
    """输入 metrics 字典（Pipeline.metrics / run_live 产出的），返回诊断条目。"""
    cfg = cfg or {}
    out: list[Finding] = []
    n = max(int(m.get("n_frames", 0)), 1)
    ate = m.get("ate") or {}
    mp = m.get("map2d") or {}
    jit = m.get("jitter") or {}
    flow = m.get("flow") or {}
    live = m.get("live") or {}
    map3d = m.get("map3d") or {}

    # ---------------- 深度/几何 ----------------
    lost = int(m.get("lost_frames", 0))
    lost_ratio = lost / n
    if lost_ratio > 0.10:
        out.append(Finding(
            CRIT, f"ICP 丢失 {lost}/{n} 帧（{lost_ratio*100:.0f}%）",
            "点云几何不足：量程被截断、成片丢点（黑/反光面）、或法向算不出来",
            "看深度图有没有大片空洞；确认 ToF 量程是否被环境限制；"
            "确认底盘速度是否随帧上报（协议 v2，稀疏时靠它兜底）"))
    elif lost_ratio > 0.02:
        out.append(Finding(
            WARN, f"ICP 偶尔丢失（{lost}/{n}）",
            "局部视角太差（正对一面墙、纯白墙、近距离贴脸）",
            "可接受；连续丢超过 0.5 s 会让地图出现断层"))

    pts = int(map3d.get("n_points", 0))
    if 0 < pts < 2000:
        out.append(Finding(
            WARN, f"3D 点云只有 {pts} 个点",
            "深度基本没进来（ToF 没开/没应答/量程全被截）",
            "先跑 docs/上机核对清单.md 第 3 步确认深度非空"))

    # ---------------- 轨迹误差 ----------------
    z = float(ate.get("rmse_z_m", 0.0) or 0.0)
    xy = float(ate.get("rmse_xy_m", 0.0) or 0.0)
    if z > 0.10 and z > 0.5 * max(xy, 1e-6):
        out.append(Finding(
            CRIT, f"垂直误差 {z*100:.0f} cm 明显大于平面 {xy*100:.0f} cm",
            "高度没约束住：视野里地面点太少，或者 height_fix 被关了",
            "确认 height_fix=True；把相机往下压一点（多看到地面）；"
            "坡道/台阶场景这条路走不通，得改用外部高度观测"))
    if xy > 0.30:
        out.append(Finding(
            WARN, f"平面轨迹误差 {xy*100:.0f} cm",
            "几何约束弱（长直走廊/量程不足）+ 速度先验不准",
            "确认底盘速度是实际值而不是指令值；走廊场景把 sparse_forward_prior 调大"))

    # ---------------- 建图 ----------------
    prec = float(mp.get("precision", 1.0) or 1.0)
    rec = float(mp.get("recall", 1.0) or 1.0)
    if prec < 0.70:
        out.append(Finding(
            WARN, f"2D 误检 {100-prec*100:.0f}%（障碍格离真值墙 >5 cm）",
            "位姿漂移把点抹开了，或者单次观测的毛刺没被回访刷掉",
            "多跑一段（回到走过的地方会刷新栅格）；确认没有持续丢帧"))
    if rec < 0.30 and n > 600:
        out.append(Finding(
            INFO, f"2D 检出仅 {rec*100:.0f}%",
            "轨迹覆盖的墙少（还没走完一圈），不是错误",
            "跑满一圈再看；短跑这个数没有意义"))

    # ---------------- 稳像 ----------------
    raw_j = float(jit.get("raw_deg_s", 0.0) or 0.0)
    stab_j = float(jit.get("stab_deg_s", 0.0) or 0.0)
    if raw_j > 20 and stab_j > 0.6 * raw_j:
        out.append(Finding(
            CRIT, f"稳像几乎没起作用（角抖动 {raw_j:.0f}→{stab_j:.0f} °/s）",
            "IMU 轴向不对、或加速度计门限把有效数据全挡了",
            "静止时看 accel 是否恰好一轴 ≈±9.8（上机清单第 4 步）；"
            "检查 alpha_rot 是否被设成 0"))
    elif raw_j > 20 and stab_j > 0.35 * raw_j:
        out.append(Finding(
            WARN, f"稳像效果偏弱（{raw_j:.0f}→{stab_j:.0f} °/s，通常能到 4–5 倍）",
            "alpha_rot 偏大（跟随太紧）或帧间隔不稳（跳帧多）",
            "把 alpha_rot 降到 0.05 试试；看 live.frames_skipped_in_socket 是否很高"))

    fr = (flow.get("raw") or {}).get("mean_px", 0.0) or 0.0
    fs = (flow.get("stab") or {}).get("mean_px", 0.0) or 0.0
    if fr > 4 and fs > 0.7 * fr:
        out.append(Finding(
            WARN, f"稳像后像素残差仍然很大（{fr:.1f}→{fs:.1f} px）",
            "抖动里有大量平移分量（不只看旋转），纯旋转补偿吃不掉",
            "正常现象：鸭子走路头部起伏 9 mm。要再压只能上平移补偿或机械减震"))

    # ---------------- 实时链路 ----------------
    if live:
        drop = float(live.get("drop_ratio", 0.0) or 0.0)
        if drop > 0.20:
            out.append(Finding(
                WARN, f"实时链路丢帧 {drop*100:.0f}%",
                "PC 端处理不过来（每帧耗时 > 帧间隔）",
                "降分辨率、关掉不需要的图层；或接受降帧（稳像仍可用）"))
        if int(live.get("reconnects", 0)) > 0:
            out.append(Finding(
                INFO, f"重连 {live['reconnects']} 次",
                "网络抖动或板端重启",
                "地图不会断；长期出现就换信道/靠近 AP"))
        q95 = ((live.get("pc_latency_ms") or {}).get("p95", 0.0) or 0.0)
        if q95 > 200:
            out.append(Finding(
                WARN, f"PC 端时延 P95 {q95:.0f} ms",
                "处理链过长或机器负载高",
                "看 timings 里哪一段最贵（map2d/map3d/icp），先降那一段的分辨率"))

    if not out:
        out.append(Finding(INFO, "没有发现异常",
                           "各项指标都在实测正常范围内",
                           "可以继续跑更长的轨迹看漂移"))
    order = {CRIT: 0, WARN: 1, INFO: 2}
    return sorted(out, key=lambda f: order.get(f.level, 9))


def format_report(findings: list[Finding]) -> str:
    lines = []
    for f in findings:
        lines.append(f"[{f.level}] {f.symptom}")
        lines.append(f"       原因：{f.cause}")
        lines.append(f"       处置：{f.action}")
    return "\n".join(lines)

#!/usr/bin/env python3
"""把官方策略在 MuJoCo 里跑出来的轨迹录成"参考动作库"。

（补充：能力边界与适用场景见 08_前沿模型与论文/能力边界.md）

为什么这么做：模仿学习（SuperMimic / 运动跟踪 / AMP / BC）都需要"参考动作"。
你手上没有 mocap，但官方 11 个策略本身就是最好的动作来源——而且它们产生的
关节轨迹天然就在 MicroDuck 的动力学里，**不需要 retarget**。

实现上不在外面复刻控制循环，而是调用 run_policy.py 自己的循环（--dump-npz），
这样观测拼装、BAM 更新顺序、初始姿态 100% 一致。

产出（每个片段两份）：
  clips/<tag>.npz   qpos / qvel / ctrl / obs / action / time
  clips/<tag>.json  元数据（策略、commit、指令、帧数、位移……）

用法：
    python record_reference.py --preset stand          # 4 s
    python record_reference.py --preset all            # 录一整套（约 2–3 分钟）
    python record_reference.py --vx 0.2 --wz 0.4 --seconds 8 --tag my_clip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "01_官方仓库", "microduck_rl")
POLICY_DIR = os.path.join(HERE, "..", "04_预训练策略")
OUT_DIR = os.path.join(HERE, "..", "09_动作库", "clips")
RUNNER = os.path.join(HERE, "run_policy.py")

# tag: (policy, vx, vy, wz, seconds)
# 实测（velstand.onnx）：前进 < 0.24 m/s 落在死区，原地转向无效，
# 后退/横移该策略不支持。所以只录真正会产生动作的组合。
PRESETS = {
    "stand":         ("velstand.onnx", 0.00, 0.00,  0.00, 4.0),
    "walk_slow":     ("velstand.onnx", 0.26, 0.00,  0.00, 8.0),
    "walk_fast":     ("velstand.onnx", 0.30, 0.00,  0.00, 8.0),
    "turn_left":     ("velstand.onnx", 0.25, 0.00,  0.50, 8.0),
    "turn_right":    ("velstand.onnx", 0.25, 0.00, -0.50, 8.0),
    "walk_and_turn": ("velstand.onnx", 0.30, 0.00,  0.80, 10.0),
}
# 早先录过但策略不支持的标签，索引里跳过
VOID_TAGS = {"walk_back", "strafe_left"}
WARMUP = 0.6   # 丢掉开头这段（等它落稳）


def sha16(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def git_commit(path: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def record(tag: str, policy_file: str, vx: float, vy: float, wz: float,
           seconds: float, freq: float, no_bam: bool) -> bool:
    policy_path = os.path.join(POLICY_DIR, policy_file)
    if not os.path.exists(policy_path):
        print(f"  [FAIL] 策略不存在：{policy_path}")
        return False

    os.makedirs(OUT_DIR, exist_ok=True)
    # 注意：不要写到工程目录再删——本机的 safe-delete 钩子会拦截 os.remove。
    # 原始文件落在系统临时目录，留着让系统自己清。
    tmp = os.path.join(tempfile.gettempdir(), f"duckref_{tag}_{os.getpid()}.npz")
    total = seconds + WARMUP

    cmd = [sys.executable, "-u", RUNNER,
           "--walking", policy_path,
           "--new-cmd-obs",
           "--lin-vel-x", str(vx),
           "--lin-vel-y", str(vy),
           "--ang-vel-z", str(wz),
           "--dump-npz", tmp,
           "--dump-seconds", f"{total:.2f}"]
    if no_bam:
        cmd.append("--no-bam")

    print(f"  录制 {tag} …")
    try:
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                           timeout=total + 40, errors="ignore")
    except subprocess.TimeoutExpired:
        print(f"  [FAIL] {tag} 超时（窗口没关？）")
        return False

    if not os.path.exists(tmp):
        tail = (r.stdout or "")[-500:] + (r.stderr or "")[-300:]
        print(f"  [FAIL] {tag} 没产出数据\n{tail}")
        return False

    d = np.load(tmp)
    skip = int(round(WARMUP * freq))
    data = {k: d[k][skip:] for k in d.files}
    d.close()

    if len(data["time"]) < 20:
        print(f"  [FAIL] {tag} 有效帧太少")
        return False

    npz_path = os.path.join(OUT_DIR, f"{tag}.npz")
    np.savez_compressed(npz_path, **data)

    base = data["qpos"][:, :3]
    meta = {
        "tag": tag,
        "policy": policy_file,
        "policy_sha256": sha16(policy_path),
        "rl_commit": git_commit(REPO),
        "control_hz": freq,
        "command": {"vx": vx, "vy": vy, "wz": wz},
        "frames": int(len(data["time"])),
        "seconds": round(float(data["time"][-1] - data["time"][0]), 3),
        "bam": not no_bam,
        "nq": int(data["qpos"].shape[1]),
        "nu": int(data["ctrl"].shape[1]),
        "obs_dim": int(data["obs"].shape[1]),
        "action_dim": int(data["action"].shape[1]),
        "displacement_m": {"x": float(base[-1, 0] - base[0, 0]),
                           "y": float(base[-1, 1] - base[0, 1])},
        "yaw_change_deg": float(np.degrees(np.arctan2(
            2 * (data["qpos"][-1, 3] * data["qpos"][-1, 6] + data["qpos"][-1, 4] * data["qpos"][-1, 5]),
            1 - 2 * (data["qpos"][-1, 5] ** 2 + data["qpos"][-1, 6] ** 2))
            - np.arctan2(2 * (data["qpos"][0, 3] * data["qpos"][0, 6] + data["qpos"][0, 4] * data["qpos"][0, 5]),
                         1 - 2 * (data["qpos"][0, 5] ** 2 + data["qpos"][0, 6] ** 2)))),
        "height_m": {"min": float(base[:, 2].min()), "max": float(base[:, 2].max())},
        "max_abs_action": float(np.abs(data["action"]).max()),
    }
    with open(os.path.join(OUT_DIR, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    m = meta
    print(f"  {tag:15s} {m['frames']:4d} 帧 {m['seconds']:5.1f}s  "
          f"位移 ({m['displacement_m']['x']:+.2f},{m['displacement_m']['y']:+.2f}) m  "
          f"高度 {m['height_m']['min']:.3f}-{m['height_m']['max']:.3f}  "
          f"|a|max {m['max_abs_action']:.1f}")
    return True


def write_index():
    """扫描 clips 目录，生成 09_动作库/README.md。"""
    rows = []
    for fn in sorted(os.listdir(OUT_DIR)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(OUT_DIR, fn), encoding="utf-8") as f:
            m = json.load(f)
        if m.get("tag") in VOID_TAGS:
            continue
        cmd = m["command"]
        rows.append("| `{}.npz` | {} | {:+.2f} / {:+.2f} / {:+.2f} | {:.1f} s | {} | "
                    "{:+.2f}, {:+.2f} | {:+.1f}° | {:.3f}–{:.3f} |".format(
                        m["tag"], m["policy"], cmd["vx"], cmd["vy"], cmd["wz"],
                        m["seconds"], m["frames"],
                        m["displacement_m"]["x"], m["displacement_m"]["y"],
                        m.get("yaw_change_deg", 0.0),
                        m["height_m"]["min"], m["height_m"]["max"]))

    md = f"""# 参考动作库

由 `07_本地仿真/record_reference.py` 从官方策略在 MuJoCo（BAM 执行器模型）里录制。
每个片段是开环录制的：策略闭环控制，人不干预。

| 文件 | 策略 | 指令 vx / vy / wz | 时长 | 帧数 | 位移 x, y (m) | 偏航 | 高度 (m) |
|---|---|---|---|---|---|---|---|
{chr(10).join(rows) if rows else '| （还没录） | | | | | | | |'}

## 数据格式（npz）

| 键 | 形状 | 含义 |
|---|---|---|
| `qpos` | (T, 21) | 广义坐标：前 7 = 躯干位姿(x,y,z,四元数)，后 14 = 关节角 |
| `qvel` | (T, 20) | 广义速度 |
| `ctrl` | (T, 14) | 实际下发的控制量（BAM 下是力矩，--no-bam 下是位置目标） |
| `obs` | (T, 61) | 策略观测（可直接用于行为克隆） |
| `action` | (T, 14) | 策略输出（BC 的标签） |
| `time` | (T,) | 秒 |

## 怎么用

```python
import numpy as np
d = np.load("09_动作库/clips/walk_slow.npz")
print(d["qpos"].shape, d["obs"].shape)   # (370, 21) (370, 61)
```

- **运动跟踪 / SuperMimic**：参考动作 = `qpos[:, 7:]`（14 个关节角），
  根位姿 = `qpos[:, :7]`，时间 = `time`。不需要 retarget。
- **行为克隆（BC）**：特征 = `obs`，标签 = `action`。注意这是"专家"轨迹，
  只覆盖了策略会去的状态，分布偏移要靠 DAgger 补。
- **训练评测**：拿 `displacement_m` 当动作质量基线，新策略不该明显差于它。

## 重新录制

```powershell
cd 07_本地仿真
.\\run.bat            # 先目视确认策略正常
python record_reference.py --preset all
```
"""
    with open(os.path.join(OUT_DIR, "..", "README.md"), "w", encoding="utf-8") as f:
        f.write(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=None, help=f"可选：{', '.join(PRESETS)} / all")
    ap.add_argument("--policy", default="velstand.onnx")
    ap.add_argument("--vx", type=float, default=0.0)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--freq", type=float, default=50.0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-bam", action="store_true")
    args = ap.parse_args()

    ok = []
    if args.preset == "all":
        for tag, (pol, vx, vy, wz, sec) in PRESETS.items():
            if record(tag, pol, vx, vy, wz, sec, args.freq, args.no_bam):
                ok.append(tag)
    elif args.preset:
        if args.preset not in PRESETS:
            raise SystemExit(f"未知 preset：{args.preset}")
        pol, vx, vy, wz, sec = PRESETS[args.preset]
        if record(args.preset, pol, vx, vy, wz, sec, args.freq, args.no_bam):
            ok.append(args.preset)
    else:
        tag = args.tag or f"clip_vx{args.vx}_wz{args.wz}".replace(".", "p")
        if record(tag, args.policy, args.vx, args.vy, args.wz, args.seconds,
                  args.freq, args.no_bam):
            ok.append(tag)

    if ok:
        write_index()
    print(f"\n完成 {len(ok)} 个片段 → 09_动作库/clips/")


if __name__ == "__main__":
    main()

"""PC 预览：不需要板子，把整套 UI 跑一遍并出图。

    python tools/preview.py                    # 全部截图 -> ./preview_out
    python tools/preview.py --only splash      # 只出开场动画

它用 `ui.gfx` 的 PIL 后端 + `core.NullPlatform`，**跑的是和板子上完全相同的
界面代码与模式状态机**，只有绘制这一层不同。所以这里看到的问题（文字溢出、
命中区错位、动效节奏）在板子上同样存在；这里没看到的问题不代表板子上没有
——板子上字体是 SourceHanSansCN，字宽和微软雅黑略有差别。

顺带把三种模式的接口也跑了一遍：假相机、假检测器、假 VLA 客户端，
用来验证"模式只产出 twist、仲裁负责交接、急停不经过模式"这几条约束。
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(HERE)
sys.path.insert(0, APP_DIR)

from PIL import Image                                             # noqa: E402

from core import (ModeManager, NullPlatform, Platform, SafetyLimits,  # noqa: E402
                  TouchJoystick, VLARemoteClient, VisualErrorDetector,
                  VisualReading, build_modes)
from core.types import Twist                                      # noqa: E402
from ui import UIApp                                              # noqa: E402
from ui.screens import (DiagnosticsScreen, HomeScreen, RunScreen,  # noqa: E402
                        SettingsScreen, SplashScreen)

OUT = os.path.join(HERE, "preview_out")


# ---------------------------------------------------------------- 假硬件
class FakeCamera:
    def read(self):
        return None

    def close(self):
        pass


class FakeDetector(VisualErrorDetector):
    """模拟一个左右摆动的目标：误差在 ±60 px 之间慢速摆动。"""

    def __init__(self):
        super().__init__(camera=FakeCamera(), target_hz=15.0)
        self.frame_hz = 15.0
        self._t = 0.0
        self._visible = True

    def start(self):
        self._running = True
        self._t = 0.0

    def latest(self, now):
        if not self._running:
            return None
        self._t = now
        import math
        err = 60.0 * math.sin(now * 1.4)
        self._visible = (now % 6.0) < 4.6
        return VisualReading(error_px=err, scale=0.2,
                             visible=self._visible, stamp=now)


class FakeVlaClient(VLARemoteClient):
    """模拟电脑端：每 120 ms 回一个意图，端到端 180 ms。"""

    def __init__(self):
        super().__init__(host="192.0.2.10", port=8765)
        self.frame_hz = 5.0
        self._seq = 0
        self._next = 0.0

    def poll(self, now):
        if now < self._next:
            return None
        self._next = now + 0.12
        self._seq += 1
        return Twist(vx=0.18, wz=0.35), now - 0.18, 180.0


def make_app(width=640, height=480):
    platform = Platform(servo=None, policy=None, imu=None,
                        camera=FakeCamera(), net=None)
    from core.platform import NullNet, NullPolicy, NullServo
    platform.servo = NullServo(14)
    platform.policy = NullPolicy()
    platform.net = NullNet("192.0.2.10")

    modes = build_modes(platform, vla_client=FakeVlaClient(),
                        detector=FakeDetector(), joystick=TouchJoystick())
    manager = ModeManager(platform, modes, SafetyLimits(), hold_s=0.3)
    app = UIApp(platform, manager, modes, width, height, version="0.2.0",
                backend="pil", assets_dir=os.path.join(APP_DIR, "assets"),
                auto_exit=False)
    return app


# ---------------------------------------------------------------- 出图
def snap(app, name, dt=1 / 30.0, frames=1, drive=True):
    """推进 frames 帧后存一张图。drive=True 时顺便推进模式仲裁。"""
    for _ in range(frames):
        if drive:
            app.manager.update(time.monotonic(), dt)
        app.frame(dt)
    path = os.path.join(OUT, f"{name}.png")
    app.canvas.save(path)
    return path


def sheet(paths, name, cols=3, pad=10, bg=(9, 13, 22)):
    ims = [Image.open(p).convert("RGB") for p in paths]
    w, h = ims[0].size
    rows = (len(ims) + cols - 1) // cols
    out = Image.new("RGB", (cols * w + (cols + 1) * pad,
                            rows * h + (rows + 1) * pad), bg)
    for i, im in enumerate(ims):
        r, c = divmod(i, cols)
        out.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    path = os.path.join(OUT, f"{name}.png")
    out.save(path)
    return path


def run_splash(app):
    app.push(SplashScreen(app), "none")
    app.frame(0.0)
    marks = [0.15, 0.45, 0.75, 1.05, 1.45, 1.90, 2.35, 2.80]
    paths, t = [], 0.0
    for m in marks:
        steps = max(1, int((m - t) * 30))
        paths.append(snap(app, f"splash_{m:.2f}", 1 / 30.0, steps))
        t = m
    return sheet(paths, "_sheet_splash", cols=4)


def run_home(app):
    app.go_home("none")
    return snap(app, "home", 1 / 30.0, 8)


def run_transition(app):
    """首页 → 模式运行页 的推屏过程。"""
    app.go_home("none")
    app.frame(1 / 30.0)
    from core.types import ModeId
    app.open_mode(ModeId.REMOTE)
    paths = [snap(app, "trans_00", 1 / 30.0, 1)]
    for i in range(1, 6):
        paths.append(snap(app, f"trans_{i:02d}", 1 / 30.0, 2))
    return sheet(paths, "_sheet_transition", cols=3)


def run_modes(app):
    from core.types import ModeId
    paths = []
    for mode_id in (ModeId.REMOTE, ModeId.VLA, ModeId.VISION):
        app.stack.clear()
        app.transition = None
        app.manager.release()
        app.go_home("none")
        app.frame(1 / 30.0)
        app.open_mode(mode_id)
        # 推进到模式真正接管（交接保持 0.3 s）
        paths.append(snap(app, f"run_{mode_id.value}", 1 / 30.0, 24))
    return sheet(paths, "_sheet_modes", cols=3)


def run_ripple(app):
    """点击涟漪：按下后连续 5 帧。"""
    app.stack.clear()
    app.transition = None
    app.manager.release()
    app.go_home("none")
    app.frame(1 / 30.0)
    app.screen.touch_down(300, 250)
    paths = [snap(app, "ripple_00", 1 / 30.0, 1)]
    for i in range(1, 5):
        paths.append(snap(app, f"ripple_{i:02d}", 1 / 30.0, 3))
    return sheet(paths, "_sheet_ripple", cols=5)


def run_misc(app):
    paths = []
    app.stack.clear()
    app.transition = None
    app.manager.release()
    app.go_home("none")
    app.frame(1 / 30.0)
    app.push(SettingsScreen(app), "push_left")
    paths.append(snap(app, "settings", 1 / 30.0, 20))
    app.stack.clear()
    app.transition = None
    app.go_home("none")
    app.frame(1 / 30.0)
    app.push(DiagnosticsScreen(app), "push_left")
    paths.append(snap(app, "diagnostics", 1 / 30.0, 20))
    return sheet(paths, "_sheet_misc", cols=2)


def run_estop(app):
    """急停后的首页：卡片应全部置灰 + 顶部红色横幅。"""
    app.stack.clear()
    app.transition = None
    app.manager.release()
    app.go_home("none")
    app.frame(1 / 30.0)
    app.estop()
    return snap(app, "home_estop", 1 / 30.0, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="all")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)

    steps = {
        "splash": run_splash,
        "home": run_home,
        "transition": run_transition,
        "modes": run_modes,
        "ripple": run_ripple,
        "misc": run_misc,
        "estop": run_estop,
    }
    names = list(steps) if args.only == "all" else [args.only]
    for name in names:
        app = make_app()
        path = steps[name](app)
        print(f"  {name:12s} -> {path}")


if __name__ == "__main__":
    main()

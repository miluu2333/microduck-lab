"""UI 主循环：屏幕栈、转场、帧率自适应、触摸分发。

三个和"能不能上真机"直接相关的设计决定，都在这里：

1. **UI 不参与 50 Hz 闭环。** 指令由 `CommandPump` 独立线程按 50 Hz 产出并
   下发，UI 线程只读遥测。评估结论是最终应把这一层也下沉到 C 守护进程
   （见 06_APP方案评估与UI设计.md §3.2），但即使留在 Python，也绝不能和
   渲染放在同一个循环里。

2. **帧率自适应。** 动画时 30 fps，静止 10 fps，**模式运行中降到 6 fps**。
   实测数据：把相机+策略塞进同一个 tick 时 tick max 会到 44 ms；
   UI 每帧几十次 draw_rect 虽小，但 30 fps × 每帧 10 ms 就是 30% 的 CPU，
   对 20 ms 预算的平衡环是实打实的挤压。运行中降帧是成本最低的保险。

3. **转场用整块位移，不用混合。** 两块画布各自画好再 blit，
   不碰 `Image.blend()`（alpha 方向语义不明确），也不做逐像素合成。
"""

import os
import time

from . import theme as T
from .anim import ease
from .gfx import Canvas
from .screens import (DiagnosticsScreen, HomeScreen, MASCOT_SIZES, RunScreen,
                      SettingsScreen, SplashScreen)

ANIM_FPS = 30
IDLE_FPS = 10
ACTIVE_FPS = 6          # 模式运行中：把 CPU 让给 50 Hz 环
PUMP_HZ = 50


class Transition:
    """转场：from → to。kind 决定位移方向。"""

    def __init__(self, kind, a, b, duration=0.32, accent=None):
        self.kind = kind
        self.a = a            # 旧屏
        self.b = b            # 新屏
        self.duration = duration
        self.accent = accent
        self.t = 0.0

    @property
    def done(self):
        return self.t >= self.duration

    def advance(self, dt):
        self.t += dt
        return self.t / self.duration


class CommandPump:
    """50 Hz 指令线程。UI 线程不碰它。"""

    def __init__(self, manager, sink=None, hz=PUMP_HZ):
        self.manager = manager
        self.sink = sink
        self.hz = hz
        self._stop = False
        self._thread = None

    def start(self):
        import threading
        self._thread = threading.Thread(target=self._run, name="cmd-pump", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self):
        period = 1.0 / self.hz
        nxt = time.monotonic()
        last = nxt
        while not self._stop:
            now = time.monotonic()
            dt = now - last
            last = now
            try:
                cmd = self.manager.update(now, dt)
                if self.sink is not None:
                    self.sink(cmd)
            except Exception as error:      # noqa: BLE001 - 线程里不能把异常吞掉
                print(f"[pump] {error!r}", flush=True)
            nxt += period
            slack = nxt - time.monotonic()
            if slack > 0:
                time.sleep(slack)
            else:
                nxt = time.monotonic()      # 落后太多就重新对齐，不追帧


class UIApp:
    def __init__(self, platform, manager, modes, width=640, height=480,
                 version="0.2.0", backend=None, assets_dir=None, display=None,
                 touch=None, sink=None, auto_exit=True):
        self.platform = platform
        self.manager = manager
        self.modes = modes
        self.mode_order = list(modes.keys())
        self.width = width
        self.height = height
        self.version = version
        self.display = display
        self.touch = touch
        self.auto_exit = auto_exit
        self.assets_dir = assets_dir or os.path.join(os.path.dirname(__file__), "..",
                                                     "assets")
        self.telemetry = platform.telemetry()
        self._tele_at = 0.0
        self.stack = []
        self.transition = None
        self.pump = CommandPump(manager, sink)

        self.canvas = Canvas(width, height, backend)
        self.buf_a = Canvas(width, height, backend)
        self.buf_b = Canvas(width, height, backend)
        self._load_fonts()
        self._load_assets()

    # ------------------------------------------------------------ 资源
    def _load_fonts(self):
        for name, size in T.FONTS.items():
            self.canvas.load_font(name, size)
            self.buf_a.load_font(name, size)
            self.buf_b.load_font(name, size)

    def _load_assets(self):
        d = self.assets_dir
        # 吉祥物两套底色：0 = 开场动画的 BG0，1 = 首页 hero 的 BG1
        for s in MASCOT_SIZES:
            self._sprite(f"mascot0{s}", os.path.join(d, f"mascot0_{s}.png"))
            self._sprite(f"mascot1{s}", os.path.join(d, f"mascot1_{s}.png"))
        for name in ("ic_remote", "ic_vla", "ic_vision", "ic_gear", "ic_pulse",
                     "ic_exit", "ic_back"):
            self._sprite(name, os.path.join(d, f"{name}.png"))

    def _sprite(self, name, path):
        for c in (self.canvas, self.buf_a, self.buf_b):
            c.load_sprite(name, path)

    # ------------------------------------------------------------ 屏幕栈
    @property
    def screen(self):
        return self.stack[-1] if self.stack else None

    def _begin(self, kind, new_screen, accent=None):
        old = self.screen
        if old is not None:
            old.on_exit()
        self.transition = Transition(kind, old, new_screen, accent=accent)
        self.stack.append(new_screen)
        new_screen.on_enter()
        if old is None:
            self.transition = None

    def push(self, screen, kind="push_left"):
        self._begin(kind, screen)

    def pop(self, kind="push_right"):
        if len(self.stack) <= 1:
            return
        old = self.stack.pop()
        old.on_exit()
        self.transition = Transition(kind, old, self.screen)
        self.screen.on_enter()

    def go_home(self, transition="push_left"):
        while len(self.stack) > 1:
            self.stack.pop().on_exit()
        if isinstance(self.screen, HomeScreen):
            self.screen.on_enter()
            return
        home = HomeScreen(self)
        self._begin(transition, home)

    def open_mode(self, mode_id):
        self.push(RunScreen(self, mode_id), "push_left")

    def stop_and_home(self):
        self.manager.release()
        self.go_home("push_right")

    def current_mode_title(self):
        mode = self.manager.current or self.manager.pending
        return mode.title if mode else "待机"

    # ------------------------------------------------------------ 动作
    def estop(self):
        self.manager.estop()
        if isinstance(self.screen, HomeScreen):
            self.screen.refresh()

    def exit_to_launcher(self):
        try:
            from maix import app as maix_app
            maix_app.switch_app("launcher")
        except Exception:      # noqa: BLE001 - PC 预览没有 maix
            if self.auto_exit:
                self.running = False

    def set_backlight(self, value):
        if self.display is not None and hasattr(self.display, "set_backlight"):
            self.display.set_backlight(max(5.0, min(100.0, value * 100)))

    def run_diagnostics(self, callback):
        """跑已有的 diagnostics.py。放线程里，避免卡住 UI。"""
        import threading

        def work():
            try:
                import diagnostics
                count = diagnostics.run()
                callback(True, f"自检通过（{count} 组基准，IMU 正常）")
            except Exception as error:      # noqa: BLE001
                callback(False, f"自检失败：{error}")

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------ 帧
    def target_fps(self):
        if self.transition is not None:
            return ANIM_FPS
        if self.manager.current is not None:
            return ACTIVE_FPS
        return ANIM_FPS if (self.screen and self.screen.tick_animating()) else IDLE_FPS

    def frame(self, dt):
        """推进一帧并返回要显示的画布。预览工具直接调它。"""
        if self.transition is not None:
            self.transition.advance(dt)
            if self.transition.done:
                self.transition = None
        screen = self.screen
        if screen is not None:
            screen.update(dt)
        now = time.monotonic()
        if now - self._tele_at > 0.25:
            self._tele_at = now
            self.telemetry = self.manager.telemetry()
            if isinstance(screen, HomeScreen):
                screen.refresh()
        return self._compose()

    def _compose(self):
        if self.transition is None:
            self.screen.draw(self.canvas)
            return self.canvas
        tr = self.transition
        if tr.a is not None:
            tr.a.draw(self.buf_a)
        tr.b.draw(self.buf_b)
        k = ease("inout", tr.t / tr.duration)
        w, h = self.width, self.height
        self.canvas.fill(T.BG1)
        if tr.kind == "push_up":
            self.canvas.blit(self.buf_a, 0, int(-h * k))
            self.canvas.blit(self.buf_b, 0, int(h * (1 - k)))
        elif tr.kind == "push_right":
            self.canvas.blit(self.buf_a, int(w * k), 0)
            self.canvas.blit(self.buf_b, int(-w * (1 - k)), 0)
        else:                                   # push_left
            self.canvas.blit(self.buf_a, int(-w * k), 0)
            self.canvas.blit(self.buf_b, int(w * (1 - k)), 0)
        if tr.accent is not None:
            # 交界处一道识别色竖条，让"换屏"有方向感
            seam = int(w * (1 - k))
            self.canvas.rect(seam - 3, 0, 6, h, tr.accent, -1)
        return self.canvas

    # ------------------------------------------------------------ 主循环
    def run(self, need_exit=None):
        self.running = True
        self.pump.start()
        self.push(SplashScreen(self), "none")
        last = time.monotonic()
        next_draw = last
        pressed = False
        try:
            while self.running:
                if need_exit is not None and need_exit():
                    break
                now = time.monotonic()
                dt = min(0.1, now - last)
                last = now

                if self.touch is not None:
                    x, y, down = self.touch.read()
                    if down and not pressed:
                        if self.screen is not None:
                            self.screen.touch_down(x, y)
                    elif not down and pressed:
                        if self.screen is not None:
                            self.screen.touch_up(x, y)
                    pressed = down

                if now >= next_draw:
                    canvas = self.frame(dt)
                    if self.display is not None:
                        self.display.show(canvas.raw())
                    next_draw = now + 1.0 / max(1, self.target_fps())
                else:
                    time.sleep(0.004)
        finally:
            self.pump.stop()
            self.manager.release()
            self.platform.close()


__all__ = ["UIApp", "CommandPump", "Transition", "ANIM_FPS", "IDLE_FPS",
           "ACTIVE_FPS", "PUMP_HZ"]

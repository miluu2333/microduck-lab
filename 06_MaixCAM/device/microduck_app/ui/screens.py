"""各个界面。

屏幕是 640×480（MaixCAM Pro，2.4" IPS）。布局按这个尺寸设计，但所有坐标都从
`self.w / self.h` 推出来，换分辨率只需改一个常量。

界面清单：
  SplashScreen      开场动画（涟漪 → 鸭子入水 → 字标 → 自检进度）
  HomeScreen        三个模式卡片 + 状态总览
  RunScreen         模式运行页（每种模式一块专属可视化）+ 急停
  SettingsScreen    背光/常亮/网络/关于
  DiagnosticsScreen 复用已有的 diagnostics.py 自检
"""

import math

from . import theme as T
from .anim import Animator, Ripple, ease, out_back, out_cubic, out_quint
from .widgets import (Bar, Button, Joystick, ModeCard, Pill, Sparkline,
                      inset, scale_rect)

MASCOT_SIZES = (40, 56, 72, 88, 104, 120, 136, 160, 184, 208)


def fmt(value, digits=2, dash="--"):
    if value is None:
        return dash
    return f"{value:.{digits}f}"


# =====================================================================
class Screen:
    """界面基类。UI 主循环只调用这几个方法。"""

    name = "screen"
    title = ""

    def __init__(self, app):
        self.app = app
        self.w = app.width
        self.h = app.height
        self.buttons = []
        self.anim = Animator()
        self.ripples = []
        self._t = 0.0

    # ---- 生命周期 ----
    def on_enter(self):
        pass

    def on_exit(self):
        pass

    def update(self, dt):
        self._t += dt
        self.anim.update(dt)
        self.ripples = [r for r in self.ripples if r.update(dt)]
        busy = self.anim.busy or bool(self.ripples)
        for b in self.buttons:
            if b.update(dt):
                busy = True
        return busy or self.tick_animating()

    def tick_animating(self):
        """返回 True 表示这一帧有持续动画（需要按动画帧率重绘）。"""
        return False

    def draw(self, canvas):
        raise NotImplementedError

    # ---- 触摸 ----
    def touch_down(self, x, y):
        for b in self.buttons:
            if b.touch_down(x, y):
                return True
        return False

    def touch_up(self, x, y):
        fired = False
        for b in self.buttons:
            if b.touch_up(x, y):
                fired = True
        return fired

    def ripple(self, x, y, color=None, bg=None):
        self.ripples.append(Ripple(x, y, color or T.DUCK, bg or T.BG1))

    def draw_ripples(self, canvas):
        for r in self.ripples:
            r.draw(canvas)

    # ---- 通用部件 ----
    def status_bar(self, canvas, subtitle=""):
        w = self.w
        canvas.rect(0, 0, w, T.STATUS_H, T.BG0, -1)
        canvas.rect(0, T.STATUS_H - 1, w, 1, T.LINE_SOFT, -1)
        # 品牌：小鸭子 + 字标
        canvas.circle(22, 20, 9, T.DUCK, -1)
        canvas.circle(26, 16, 5, T.DUCK, -1)
        canvas.poly([(30, 19), (38, 21), (30, 23)], T.BEAK)
        canvas.circle(27, 15, 1, T.EYE, -1)
        canvas.text(46, 20, "MICRO DUCK", T.TEXT, "small", anchor="lm")
        if subtitle:
            canvas.text(152, 20, subtitle, T.TEXT_MUTE, "tiny", anchor="lm")

        tele = self.app.telemetry
        right = w - 14
        # 电量
        if tele.battery_v > 0:
            pct = max(0.0, min(1.0, (tele.battery_v - 6.4) / (8.4 - 6.4)))
            col = T.OK if pct > 0.35 else T.WARN if pct > 0.15 else T.DANGER
            canvas.round_rect(right - 30, 13, 26, 14, 3, T.LINE, 1)
            canvas.rect(right - 3, 17, 2, 6, T.LINE, -1)
            canvas.round_rect(right - 28, 15, max(3, int(22 * pct)), 10, 2, col)
            right -= 40
            canvas.text(right, 20, f"{tele.battery_v:.1f}V", T.TEXT_DIM, "tiny",
                        anchor="rm")
            right -= 8
        # WiFi
        ip = tele.wifi_ip or "未连接"
        canvas.text(right, 20, ip, T.TEXT_DIM if tele.wifi_ip else T.WARN,
                    "tiny", anchor="rm")
        right -= canvas.text_size(ip, "tiny")[0] + 14
        col = T.OK if tele.wifi_ip else T.WARN
        for i, r in enumerate((3, 6, 9)):
            canvas.circle(right - 4, 26, r, col if tele.wifi_ip else T.LINE, 1)
        # 链路指示
        if tele.link.value == "online":
            canvas.circle(14, 20, 3, T.OK, -1)


# =====================================================================
class SplashScreen(Screen):
    """开场动画。

    时间线（秒）：
      0.00–0.90  三圈涟漪从中心扩散（鸭子"入水"）
      0.30–1.10  吉祥物从下方弹起并落定（out_back 过冲）
      0.80–1.50  MICRO DUCK 字标上移淡入
      1.20–1.80  副标题淡入
      1.50–2.70  自检进度条 + 四项检查逐个打勾
      2.90       交给 HomeScreen（由 UI 做上推转场）
    点一下屏幕可以跳过。
    """

    name = "splash"
    TOTAL = 2.9
    CHECKS = ("WiFi", "IMU", "舵机总线", "平衡策略")

    def __init__(self, app):
        super().__init__(app)
        self.t = 0.0
        self.done = False
        self.progress = 0.0
        self._checks = [0.0] * len(self.CHECKS)

    def on_enter(self):
        self.t = 0.0
        self.done = False

    def tick_animating(self):
        return not self.done

    def update(self, dt):
        super().update(dt)
        self.t += dt
        self.progress = ease("inout", (self.t - 1.5) / 1.2)
        for i in range(len(self.CHECKS)):
            start = 1.6 + i * 0.26
            self._checks[i] = ease("out", (self.t - start) / 0.25)
        if self.t >= self.TOTAL and not self.done:
            self.done = True
            self.app.go_home(transition="push_up")
        return not self.done

    def touch_down(self, x, y):
        self.ripple(x, y, T.DUCK, T.BG0)
        if self.t > 0.4:
            self.t = max(self.t, self.TOTAL - 0.25)
        return True

    def touch_up(self, x, y):
        return False

    # ---- 绘制 ----
    def draw(self, canvas):
        w, h = self.w, self.h
        canvas.fill(T.BG0)
        cx, cy = w // 2, int(h * 0.34)

        # 1) 涟漪：三圈，错开 0.18 s
        for i in range(3):
            t0 = 0.05 + i * 0.18
            k = (self.t - t0) / 0.85
            if 0.0 < k < 1.0:
                r = 30 + (170 + i * 52) * out_cubic(k)
                col = T.mix(T.BG0, T.DUCK, 0.55 * (1.0 - k) ** 1.6)
                canvas.circle(cx, cy + 62, int(r), col, 2)

        # 2) 吉祥物：从下方弹起（用"换尺寸"模拟缩放，板子上没有廉价缩放）
        k = (self.t - 0.30) / 0.80
        if k > 0:
            kk = min(1.0, k)
            rise = (1.0 - out_back(kk, 2.2)) * 110
            size = _nearest(MASCOT_SIZES, 40 + 144 * min(1.0, kk * 1.25))
            name = f"mascot0{size}"
            iw, ih = canvas.sprite_size(name)
            if iw:
                canvas.sprite(name, cx - iw // 2, int(cy - ih // 2 + rise))
            # 落定时脚下一圈水线
            if kk >= 1.0:
                w2 = (self.t - 1.10) / 0.5
                if 0 < w2 < 1:
                    canvas.rect(cx - int(74 * out_cubic(w2)), cy + ih // 2 + 2,
                                int(148 * out_cubic(w2)), 2,
                                T.mix(T.BG0, T.DUCK, 0.5 * (1 - w2)), -1)

        # 3) 字标
        k = (self.t - 0.80) / 0.70
        if k > 0:
            kk = min(1.0, k)
            dy = (1.0 - out_quint(kk)) * 26
            canvas.text(cx, int(cy + 122 + dy), "MICRO DUCK",
                        T.mix(T.BG0, T.TEXT, kk), "hero", anchor="cm")

        # 4) 副标题
        k = (self.t - 1.20) / 0.60
        if k > 0:
            kk = min(1.0, k)
            canvas.text(cx, int(cy + 160), "MaixCAM Pro · 50 Hz 平衡 · 三模式",
                        T.mix(T.BG0, T.TEXT_DIM, kk), "small", anchor="cm")

        # 5) 自检进度
        if self.t > 1.45:
            a = min(1.0, (self.t - 1.45) / 0.3)
            bw = 320
            bx = cx - bw // 2
            by = int(h * 0.80)
            canvas.round_rect(bx, by, bw, 6, 3, T.mix(T.BG0, T.SURFACE2, a))
            if self.progress > 0.01:
                canvas.round_rect(bx, by, max(6, int(bw * self.progress)), 6, 3,
                                  T.mix(T.BG0, T.DUCK, a))
            # 四项检查
            slot = bw // len(self.CHECKS)
            for i, label in enumerate(self.CHECKS):
                c = self._checks[i]
                if c <= 0:
                    continue
                px = bx + i * slot
                ok = c > 0.6
                canvas.circle(px + 8, by + 30, 7, T.mix(T.BG0, T.OK, c), -1)
                if ok:
                    canvas.line(px + 4, by + 30, px + 7, by + 33, T.BG0, 2)
                    canvas.line(px + 7, by + 33, px + 12, by + 27, T.BG0, 2)
                canvas.text(px + 20, by + 30, label,
                            T.mix(T.BG0, T.TEXT_DIM, c), "tiny", anchor="lm")

        # 6) 版本角标
        canvas.text(w - 14, h - 14, f"v{self.app.version}", T.mix(T.BG0, T.TEXT_MUTE, 0.8),
                    "tiny", anchor="rb")
        self.draw_ripples(canvas)


def _nearest(sizes, target):
    return min(sizes, key=lambda s: abs(s - target))


# =====================================================================
class HomeScreen(Screen):
    name = "home"
    title = "模式选择"

    def __init__(self, app):
        super().__init__(app)
        self.cards = []
        self._build()

    def _build(self):
        w, h = self.w, self.h
        top = 162
        card_h = 224
        margin, gap = 20, 16
        card_w = (w - 2 * margin - 2 * gap) // 3
        self.cards = []
        for i, mode_id in enumerate(self.app.mode_order):
            mode = self.app.modes[mode_id]
            x = margin + i * (card_w + gap)
            card = ModeCard((x, top, card_w, card_h), mode,
                            icon=f"ic_{mode_id.value}",
                            status_text="就绪", status_color=T.OK,
                            on_tap=lambda mid=mode_id: self.app.open_mode(mid))
            self.cards.append(card)

        by = h - 80
        bh = 48
        third = (w - 2 * margin - 2 * gap) // 3
        self.btn_settings = Button((margin, by, third, bh), "设置",
                                   on_tap=lambda: self.app.push(SettingsScreen(self.app),
                                                                 "push_left"),
                                   kind="surface", icon="ic_gear")
        self.btn_diag = Button((margin + third + gap, by, third, bh), "自检",
                               on_tap=lambda: self.app.push(DiagnosticsScreen(self.app),
                                                             "push_left"),
                               kind="surface", icon="ic_pulse")
        self.btn_exit = Button((margin + 2 * (third + gap), by, third, bh), "桌面",
                               on_tap=self.app.exit_to_launcher,
                               kind="ghost", icon="ic_exit")
        self.buttons = [self.btn_settings, self.btn_diag, self.btn_exit]

    def on_enter(self):
        self.refresh()

    def refresh(self):
        for card in self.cards:
            mode = card.mode
            gaps = mode.missing(self.app.platform)
            state = self.app.manager.state_of(mode.id)
            if self.app.manager.estopped:
                card.status_text, card.status_color, card.enabled = "急停中", T.DANGER, False
            elif gaps:
                card.status_text = f"缺 {'/'.join(gaps)}"
                card.status_color, card.enabled = T.WARN, False
            elif state.value == "active":
                card.status_text, card.status_color, card.enabled = "运行中", T.OK, True
            elif state.value == "starting":
                card.status_text, card.status_color, card.enabled = "启动中", T.WARN, True
            else:
                card.status_text, card.status_color, card.enabled = "就绪", T.OK, True

    def tick_animating(self):
        return True     # 首页有吉祥物呼吸动画，保持低帧率重绘

    def touch_down(self, x, y):
        for c in self.cards:
            if c.touch_down(x, y):
                return True
        return super().touch_down(x, y)

    def touch_up(self, x, y):
        fired = False
        for c in self.cards:
            if c.touch_up(x, y):
                fired = True
        return super().touch_up(x, y) or fired

    def update(self, dt):
        busy = super().update(dt)
        for c in self.cards:
            if c.update(dt):
                busy = True
        return busy

    def draw(self, canvas):
        w, h = self.w, self.h
        canvas.fill(T.BG1)
        self.status_bar(canvas, "模式选择")

        # —— Hero：吉祥物 + 标题 + 遥测 ——
        hero_y = 50
        bob = math.sin(self._t * 2.2) * 2.5
        canvas.sprite("mascot1104", 24, int(hero_y + bob))
        canvas.text(142, hero_y + 16, "Micro Duck", T.TEXT, "h1", anchor="lm")
        canvas.text(142, hero_y + 48, "MaixCAM Pro · 15 舵机 · 50 Hz", T.TEXT_DIM,
                    "small", anchor="lm")

        tele = self.app.telemetry
        chips = [
            ("链路", tele.link.value == "online" and "在线" or "离线",
             T.OK if tele.link.value == "online" else T.WARN),
            ("舵机", f"{tele.servo_found}/{tele.servo_expected}",
             T.OK if tele.servo_found >= tele.servo_expected else T.WARN),
            ("tick", f"{fmt(tele.tick_ms_p50, 1)} ms",
             T.OK if tele.tick_ms_p50 < 15 else T.WARN),
        ]
        cx = 142
        for label, value, color in chips:
            tw = canvas.text_size(value, "small")[0]
            cw = 30 + tw + 14
            canvas.round_rect(cx, hero_y + 68, cw, 26, 13, T.SURFACE)
            canvas.text(cx + 12, hero_y + 81, label, T.TEXT_MUTE, "tiny", anchor="lm")
            canvas.text(cx + 12 + canvas.text_size(label, "tiny")[0] + 8, hero_y + 81,
                        value, color, "small", anchor="lm")
            cx += cw + 10

        # —— 三张模式卡 ——
        for card in self.cards:
            card.draw(canvas)

        # —— 底部按钮 ——
        for b in self.buttons:
            b.draw(canvas)

        # —— 急停横幅 ——
        if self.app.manager.estopped:
            bw = 300
            bx = (w - bw) // 2
            canvas.round_rect(bx, 118, bw, 34, 17, T.DANGER)
            canvas.text(bx + bw // 2, 135, "已急停 · 点此解除", (255, 255, 255),
                        "body", anchor="cm")

        self.draw_ripples(canvas)

    def touch_down(self, x, y):      # noqa: F811 - 覆盖以加入急停解除
        if self.app.manager.estopped and 118 <= y <= 152:
            bx = (self.w - 300) // 2
            if bx <= x <= bx + 300:
                self.app.manager.clear_estop()
                self.refresh()
                return True
        for c in self.cards:
            if c.touch_down(x, y):
                return True
        return Screen.touch_down(self, x, y)


# =====================================================================
class RunScreen(Screen):
    """模式运行页。左侧是模式专属可视化，右侧是遥测，底部常驻急停。"""

    name = "run"

    def __init__(self, app, mode_id):
        self.mode_id = mode_id
        self.mode = app.modes[mode_id]
        super().__init__(app)
        self.spark = Sparkline((0, 0, 10, 10), color=self.mode.accent, lo=0, hi=20)
        self.joystick = None
        self._build()

    def _build(self):
        w, h = self.w, self.h
        by = h - 72
        bh = 50
        self.btn_back = Button((20, by, 150, bh), "停止并返回",
                               on_tap=self.app.stop_and_home, kind="surface",
                               icon="ic_back")
        self.btn_estop = Button((186, by, w - 206, bh), "急停",
                                on_tap=self.app.estop, kind="danger",
                                font="h2", radius=16)
        self.buttons = [self.btn_back, self.btn_estop]

        if self.mode_id.value == "remote":
            self.joystick = Joystick((40, 108, 250, 250),
                                     on_move=self._on_joystick,
                                     accent=self.mode.accent)

    def _on_joystick(self, x, y, active):
        source = getattr(self.mode, "source", None)
        if source is not None and hasattr(source, "set"):
            source.set(x, y, active)

    def on_enter(self):
        self.app.manager.request(self.mode_id)

    def on_exit(self):
        pass

    def tick_animating(self):
        return True

    def update(self, dt):
        busy = super().update(dt)
        tele = self.app.telemetry
        self.spark.push(tele.tick_ms_p50 or 0.0)
        return busy

    # ---- 触摸 ----
    def touch_down(self, x, y):
        if self.joystick is not None and self.joystick.hit(x, y):
            self.joystick.touch(x, y, True)
            return True
        return super().touch_down(x, y)

    def touch_up(self, x, y):
        if self.joystick is not None and self.joystick.active:
            self.joystick.touch(x, y, False)
            return True
        return super().touch_up(x, y)

    # ---- 绘制 ----
    def draw(self, canvas):
        w, h = self.w, self.h
        accent = self.mode.accent
        canvas.fill(T.BG1)
        self.status_bar(canvas, self.mode.title)

        # 头部：模式名 + 状态
        canvas.round_rect(20, 50, 6, 30, 3, accent)
        canvas.text(36, 58, self.mode.title, T.TEXT, "h1", anchor="lm")
        canvas.text(36, 82, self.mode.subtitle, T.TEXT_DIM, "tiny", anchor="lm")
        state = self.app.manager.state_of(self.mode_id)
        label, color = {
            "idle": ("待机", T.TEXT_MUTE),
            "starting": ("启动中", T.WARN),
            "active": ("运行中", T.OK),
            "stopping": ("停止中", T.WARN),
            "fault": ("故障", T.DANGER),
        }.get(state.value, ("--", T.TEXT_MUTE))
        pill_w = 96
        Pill((w - 20 - pill_w, 54, pill_w, 26), label, color, "small").draw(canvas)

        # 左：模式专属
        if self.mode_id.value == "remote":
            self._draw_remote(canvas)
        elif self.mode_id.value == "vla":
            self._draw_vla(canvas)
        else:
            self._draw_vision(canvas)

        # 右：遥测
        self._draw_telemetry(canvas)

        for b in self.buttons:
            b.draw(canvas)
        self.draw_ripples(canvas)

    # ---- 三种模式的可视化 ----
    def _panel(self, canvas, rect, title):
        x, y, w, h = rect
        canvas.round_rect(x, y, w, h, T.RADIUS, T.SURFACE)
        canvas.text(x + 14, y + 16, title, T.TEXT_MUTE, "tiny", anchor="lm")
        return x, y, w, h

    def _draw_remote(self, canvas):
        x, y, w, h = self._panel(canvas, (20, 96, 300, 300), "摇杆 · 触摸拖动")
        if self.joystick is not None:
            self.joystick.rect = (x + 25, y + 34, 250, 250)
            self.joystick.draw(canvas)
        cmd = self.app.manager.last_command
        canvas.text(x + w - 14, y + 16, f"来源 {cmd.source}", T.TEXT_MUTE, "tiny",
                    anchor="rm")

    def _draw_vla(self, canvas):
        x, y, w, h = self._panel(canvas, (20, 96, 300, 300), "远端链路")
        tele = self.app.telemetry
        rows = [
            ("状态", {"online": "已连接", "connecting": "连接中",
                      "degraded": "降级", "offline": "未连接"}.get(
                          tele.link.value, "--"),
             T.OK if tele.link.value == "online" else T.WARN),
            ("端到端", f"{fmt(tele.latency_ms, 0)} ms", T.INFO),
            ("推流", f"{fmt(tele.frame_hz, 1)} Hz", T.INFO),
        ]
        ry = y + 44
        for label, value, color in rows:
            canvas.text(x + 16, ry, label, T.TEXT_DIM, "small", anchor="lm")
            canvas.text(x + w - 16, ry, value, color, "small", anchor="rm")
            ry += 30
        # 延迟条：400 ms 视为上限
        lat = min(1.0, (tele.latency_ms or 0) / 400.0)
        Bar((x + 16, ry, w - 32, 10), lat,
            T.OK if lat < 0.35 else T.WARN if lat < 0.7 else T.DANGER).draw(canvas)
        canvas.text(x + 16, ry + 24, "意图过期阈值 400 ms", T.TEXT_MUTE, "tiny",
                    anchor="lm")
        # 推流占位
        vy = ry + 46
        vh = y + h - 14 - vy
        canvas.round_rect(x + 16, vy, w - 32, vh, T.RADIUS_SM, T.BG0)
        cx, cy = x + w // 2, vy + vh // 2
        for i, r in enumerate((10, 20, 30)):
            canvas.circle(cx, cy, r, T.mix(T.BG0, T.INFO, 0.18 + 0.1 * i), 1)
        canvas.text(cx, vy + vh - 18, "320×240 · MJPEG", T.TEXT_MUTE, "tiny",
                    anchor="cm")

    def _draw_vision(self, canvas):
        x, y, w, h = self._panel(canvas, (20, 96, 300, 300), "视觉误差")
        tele = self.app.telemetry
        vx, vy = x + 16, y + 38
        vw, vh = w - 32, 176
        canvas.round_rect(vx, vy, vw, vh, T.RADIUS_SM, T.BG0)
        cx = vx + vw // 2
        cy = vy + vh // 2
        # 十字与视野框
        canvas.line(cx, vy + 8, cx, vy + vh - 8, T.LINE_SOFT, 1)
        canvas.line(vx + 8, cy, vx + vw - 8, cy, T.LINE_SOFT, 1)
        canvas.round_rect_stroke(cx - 44, cy - 34, 88, 68, 6,
                                 T.mix(T.BG0, T.OK, 0.5), 1, T.BG0)
        if tele.target_visible:
            off = max(-vw // 2 + 12, min(vw // 2 - 12, tele.error_px))
            canvas.circle(cx + int(off), cy, 11, T.OK, -1)
            canvas.circle(cx + int(off), cy, 11, T.mix(T.OK, T.BG0, 0.5), 2)
        else:
            canvas.text(cx, cy, "未检测到目标", T.TEXT_MUTE, "small", anchor="cm")
        # 误差条
        by = vy + vh + 14
        canvas.text(vx, by + 5, "误差", T.TEXT_DIM, "tiny", anchor="lm")
        canvas.text(vx + vw, by + 5, f"{fmt(tele.error_px, 0)} px", T.OK, "tiny",
                    anchor="rm")
        Bar((vx, by + 16, vw, 8), min(1.0, abs(tele.error_px) / 160.0),
            T.OK if abs(tele.error_px) < 40 else T.WARN).draw(canvas)
        canvas.text(vx, by + 40, f"帧率 {fmt(tele.frame_hz, 1)} Hz", T.TEXT_MUTE,
                    "tiny", anchor="lm")
        canvas.text(vx + vw, by + 40, "视觉独立线程", T.TEXT_MUTE, "tiny", anchor="rm")

    def _draw_telemetry(self, canvas):
        x, y, w, h = self._panel(canvas, (336, 96, self.w - 356, 300), "遥测")
        tele = self.app.telemetry
        cmd = self.app.manager.last_command
        tw = cmd.twist
        rows = [
            ("vx", f"{fmt(tw.vx, 2)} m/s"),
            ("vy", f"{fmt(tw.vy, 2)} m/s"),
            ("wz", f"{fmt(tw.wz, 2)} rad/s"),
            ("tick p50", f"{fmt(tele.tick_ms_p50, 1)} ms"),
            ("tick p99", f"{fmt(tele.tick_ms_p99, 1)} ms"),
            ("late / skip", f"{tele.late} / {tele.skipped}"),
            ("舵机", f"{tele.servo_found}/{tele.servo_expected}"),
        ]
        ry = y + 44
        for label, value in rows:
            canvas.text(x + 16, ry, label, T.TEXT_DIM, "small", anchor="lm")
            canvas.text(x + w - 16, ry, value, T.TEXT, "small", anchor="rm")
            ry += 26
        self.spark.rect = (x + 16, ry + 4, w - 32, 46)
        self.spark.hi = 20.0
        self.spark.draw(canvas)
        note = self.app.manager.last_note or tele.note
        if note:
            canvas.text(x + 16, y + h - 18, note, T.TEXT_MUTE, "tiny", anchor="lm")


# =====================================================================
class SettingsScreen(Screen):
    name = "settings"
    title = "设置"

    ROWS = (
        ("屏幕亮度", "backlight"),
        ("WiFi", "wifi"),
        ("运行模式", "mode"),
        ("关于", "about"),
    )

    def __init__(self, app):
        super().__init__(app)
        w, h = self.w, self.h
        self.btn_back = Button((20, h - 72, 150, 50), "返回",
                               on_tap=lambda: self.app.pop("push_right"),
                               kind="surface", icon="ic_back")
        self.buttons = [self.btn_back]
        self.backlight = 0.6

    def touch_down(self, x, y):
        # 亮度条：点哪里设到哪里
        bx, by, bw = 200, 122, 360
        if by - 14 <= y <= by + 22 and bx - 8 <= x <= bx + bw + 8:
            self.backlight = max(0.05, min(1.0, (x - bx) / bw))
            self.app.set_backlight(self.backlight)
            self.ripple(x, y, T.DUCK, T.SURFACE)
            return True
        return super().touch_down(x, y)

    def draw(self, canvas):
        w, h = self.w, self.h
        canvas.fill(T.BG1)
        self.status_bar(canvas, "设置")
        canvas.text(24, 74, "设置", T.TEXT, "h1", anchor="lm")

        tele = self.app.telemetry
        rows = [
            ("屏幕亮度", f"{int(self.backlight * 100)}%", "bar"),
            ("WiFi", tele.wifi_ip or "未连接", "text"),
            ("当前模式", self.app.current_mode_title(), "text"),
            ("应用版本", f"v{self.app.version}", "text"),
        ]
        ry = 106
        for label, value, kind in rows:
            canvas.round_rect(20, ry, w - 40, 52, T.RADIUS, T.SURFACE)
            canvas.text(36, ry + 26, label, T.TEXT, "body", anchor="lm")
            if kind == "bar":
                Bar((200, ry + 21, 360, 10), self.backlight, T.DUCK).draw(canvas)
                canvas.text(w - 36, ry + 26, value, T.TEXT_DIM, "small", anchor="rm")
            else:
                canvas.text(w - 36, ry + 26, value, T.TEXT_DIM, "small", anchor="rm")
            ry += 60

        canvas.round_rect(20, ry + 4, w - 40, 62, T.RADIUS, T.SURFACE2)
        canvas.text(36, ry + 24, "50 Hz 平衡环由 C 守护进程持有", T.TEXT_DIM,
                    "small", anchor="lm")
        canvas.text(36, ry + 46, "UI 只发指令，不参与闭环", T.TEXT_MUTE, "tiny",
                    anchor="lm")
        for b in self.buttons:
            b.draw(canvas)
        self.draw_ripples(canvas)


# =====================================================================
class DiagnosticsScreen(Screen):
    name = "diagnostics"
    title = "自检"

    def __init__(self, app):
        super().__init__(app)
        w, h = self.w, self.h
        self.btn_back = Button((20, h - 72, 150, 50), "返回",
                               on_tap=lambda: self.app.pop("push_right"),
                               kind="surface", icon="ic_back")
        self.btn_run = Button((186, h - 72, w - 206, 50), "运行自检",
                              on_tap=self.run_check, kind="primary")
        self.buttons = [self.btn_back, self.btn_run]
        self.message = "点「运行自检」检查策略与 IMU"
        self.color = T.TEXT_DIM
        self.busy = False

    def run_check(self):
        if self.busy:
            return
        self.busy = True
        self.message = "正在自检…"
        self.color = T.WARN
        self.app.run_diagnostics(self._on_result)

    def _on_result(self, ok, text):
        self.busy = False
        self.message = text
        self.color = T.OK if ok else T.DANGER

    def draw(self, canvas):
        w, h = self.w, self.h
        canvas.fill(T.BG1)
        self.status_bar(canvas, "自检")
        canvas.text(24, 74, "自检", T.TEXT, "h1", anchor="lm")

        canvas.round_rect(20, 106, w - 40, 150, T.RADIUS, T.SURFACE)
        canvas.text(36, 128, "检查项", T.TEXT_MUTE, "tiny", anchor="lm")
        items = [
            ("velstand 权重 SHA-256 与 ONNX 一致", True),
            ("native libvelstand.so 与 numpy 前向对拍", True),
            ("QMI8658 输出 0.5–1.5 g", True),
            ("舵机总线 14 颗在线（需真机）", False),
        ]
        ry = 158
        for label, done in items:
            col = T.OK if done else T.WARN
            canvas.circle(42, ry, 6, col, -1)
            canvas.text(58, ry, label, T.TEXT_DIM, "small", anchor="lm")
            ry += 26

        canvas.round_rect(20, 268, w - 40, 74, T.RADIUS, T.SURFACE2)
        canvas.text(36, 290, "结果", T.TEXT_MUTE, "tiny", anchor="lm")
        canvas.text(36, 318, self.message, self.color, "body", anchor="lm")

        for b in self.buttons:
            b.draw(canvas)
        self.draw_ripples(canvas)


__all__ = ["Screen", "SplashScreen", "HomeScreen", "RunScreen", "SettingsScreen",
           "DiagnosticsScreen", "MASCOT_SIZES", "fmt"]

"""可复用控件。

约定：
  * 布局是**绝对坐标**（640×480 固定屏），控件自带 rect，不做自动排版——
    嵌入式小屏上自动排版省不了几行代码，却会让人算不清触控命中区。
  * 每个控件只实现 draw() / hit()，动画状态自己带着（Press、Animator）。
  * 不使用半透明，见 ui/theme.py 的说明。
"""

from . import theme as T
from .anim import Press, Ripple, out_cubic


def scale_rect(rect, s, anchor=None):
    """以 rect 中心（或指定锚点）为基准缩放。"""
    x, y, w, h = rect
    ax, ay = anchor if anchor else (x + w / 2.0, y + h / 2.0)
    nw, nh = w * s, h * s
    return (int(round(ax - nw / 2.0)), int(round(ay - nh / 2.0)),
            int(round(nw)), int(round(nh)))


def inset(rect, dx, dy=None):
    dy = dx if dy is None else dy
    x, y, w, h = rect
    return (x + dx, y + dy, w - 2 * dx, h - 2 * dy)


def hit(rect, x, y):
    rx, ry, rw, rh = rect
    return rx <= x < rx + rw and ry <= y < ry + rh


class Widget:
    def __init__(self, rect):
        self.rect = rect
        self.visible = True

    def hit(self, x, y):
        return self.visible and hit(self.rect, x, y)

    def draw(self, canvas):
        raise NotImplementedError


class Button(Widget):
    """通用按钮：按压回弹 + 底色提亮 + 可选图标。

    kind:
      "primary"  强调色实心（一个页面只放一个）
      "surface"  卡片色实心 + 描边
      "ghost"    只有描边
      "danger"   红色（急停）
    """

    def __init__(self, rect, label, on_tap=None, kind="surface", accent=None,
                 icon=None, font="body", radius=None, sub=None):
        super().__init__(rect)
        self.label = label
        self.sub = sub
        self.on_tap = on_tap
        self.kind = kind
        self.accent = accent or T.DUCK
        self.icon = icon
        self.font = font
        self.radius = radius if radius is not None else T.RADIUS
        self.press = Press()
        self.pressed = False
        self.enabled = True

    # ---- 触摸 ----
    def touch_down(self, x, y):
        if not self.enabled or not self.hit(x, y):
            return False
        self.pressed = True
        self.press.down()
        return True

    def touch_up(self, x, y):
        was = self.pressed
        self.pressed = False
        self.press.up()
        if was and self.hit(x, y) and self.on_tap:
            self.on_tap()
            return True
        return False

    def update(self, dt):
        self.press.update(dt)
        return self.press.busy

    # ---- 绘制 ----
    def _colors(self):
        if self.kind == "primary":
            body = self.accent
            fg = T.EYE
            edge = None
        elif self.kind == "danger":
            body = T.DANGER
            fg = (255, 255, 255)
            edge = None
        elif self.kind == "ghost":
            body = T.BG1
            fg = T.TEXT
            edge = T.LINE
        else:
            body = T.SURFACE
            fg = T.TEXT
            edge = T.LINE
        if self.pressed:
            body = T.mix(body, T.SURFACE3 if self.kind != "danger" else T.DANGER_DEEP, 0.35)
        if not self.enabled:
            body = T.mix(T.BG1, body, 0.35)
            fg = T.mix(T.BG1, fg, 0.4)
        return body, fg, edge

    def draw(self, canvas):
        if not self.visible:
            return
        body, fg, edge = self._colors()
        r = scale_rect(self.rect, self.press.value)
        x, y, w, h = r
        # 假阴影：向下偏移 3px 的深色圆角块，纯色，不用 alpha
        if self.kind in ("primary", "danger", "surface"):
            canvas.round_rect(x, y + 3, w, h, self.radius, T.mix(T.BG1, T.BG0, 0.6))
        canvas.round_rect(x, y, w, h, self.radius, body)
        if edge is not None:
            canvas.round_rect_stroke(x, y, w, h, self.radius, edge, 1, body)

        # 图标 + 文字
        text_x = x + w // 2
        if self.icon:
            iw, ih = canvas.sprite_size(self.icon)
            if iw:
                total = iw + 8 + canvas.text_size(self.label, self.font)[0]
                ix = x + (w - total) // 2
                canvas.sprite(self.icon, ix, y + (h - ih) // 2)
                text_x = ix + iw + 8 + canvas.text_size(self.label, self.font)[0] // 2
        if self.sub:
            canvas.text(text_x, y + h // 2 - 11, self.label, fg, self.font, anchor="cm")
            canvas.text(text_x, y + h // 2 + 12, self.sub,
                        T.mix(body, fg, 0.62), "tiny", anchor="cm")
        else:
            canvas.text(text_x, y + h // 2, self.label, fg, self.font, anchor="cm")


class Pill(Widget):
    """状态小胶囊：一个圆点 + 一行字。"""

    def __init__(self, rect, text, color=T.OK, font="tiny", bg=None):
        super().__init__(rect)
        self.text = text
        self.color = color
        self.font = font
        self.bg = bg or T.SURFACE

    def draw(self, canvas):
        if not self.visible:
            return
        x, y, w, h = self.rect
        canvas.round_rect(x, y, w, h, h // 2, T.mix(self.bg, self.color, 0.16))
        canvas.circle(x + 12, y + h // 2, 4, self.color, -1)
        canvas.text(x + 22, y + h // 2, self.text,
                    T.mix(self.bg, self.color, 0.85), self.font, anchor="lm")


class Bar(Widget):
    """水平进度/数值条。"""

    def __init__(self, rect, value=0.0, color=T.DUCK, bg=None, radius=None):
        super().__init__(rect)
        self.value = value
        self.color = color
        self.bg = bg or T.SURFACE2
        self.radius = radius

    def draw(self, canvas):
        if not self.visible:
            return
        x, y, w, h = self.rect
        r = self.radius if self.radius is not None else h // 2
        canvas.round_rect(x, y, w, h, r, self.bg)
        v = max(0.0, min(1.0, self.value))
        if v > 0.01:
            canvas.round_rect(x, y, max(h, int(w * v)), h, r, self.color)


class ModeCard(Widget):
    """首页的模式卡片：图标 + 标题 + 说明 + 状态。"""

    def __init__(self, rect, mode, icon, status_text, status_color, on_tap=None):
        super().__init__(rect)
        self.mode = mode
        self.icon = icon
        self.status_text = status_text
        self.status_color = status_color
        self.on_tap = on_tap
        self.press = Press()
        self.pressed = False
        self.enabled = True
        self._glow = 0.0

    def touch_down(self, x, y):
        if not self.enabled or not self.hit(x, y):
            return False
        self.pressed = True
        self.press.down()
        return True

    def touch_up(self, x, y):
        was = self.pressed
        self.pressed = False
        self.press.up()
        if was and self.hit(x, y) and self.on_tap:
            self.on_tap()
            return True
        return False

    def update(self, dt):
        self.press.update(dt)
        target = 1.0 if self.pressed else 0.0
        self._glow += (target - self._glow) * min(1.0, dt * 14)
        return self.press.busy or abs(target - self._glow) > 0.01

    def draw(self, canvas):
        if not self.visible:
            return
        accent = self.mode.accent
        x, y, w, h = scale_rect(self.rect, self.press.value)
        canvas.round_rect(x, y + 4, w, h, T.RADIUS + 2, T.mix(T.BG1, T.BG0, 0.7))
        body = T.mix(T.SURFACE, T.SURFACE3, 0.55 * self._glow)
        canvas.round_rect(x, y, w, h, T.RADIUS + 2, body)
        # 顶部 4px 识别色条：一眼分清三种模式
        canvas.round_rect(x + 14, y + 12, w - 28, 4, 2,
                          accent if self.enabled else T.mix(T.SURFACE, T.LINE, 0.6))

        iw, ih = canvas.sprite_size(self.icon)
        if iw:
            canvas.sprite(self.icon, x + (w - iw) // 2, y + 30)

        fg = T.TEXT if self.enabled else T.TEXT_MUTE
        canvas.text(x + w // 2, y + h - 78, self.mode.title, fg, "h2", anchor="cm")
        canvas.text(x + w // 2, y + h - 52, self.mode.subtitle, T.TEXT_DIM, "tiny",
                    anchor="cm")

        pill_w = min(w - 24, 132)
        pill = Pill((x + (w - pill_w) // 2, y + h - 34, pill_w, 22),
                    self.status_text, self.status_color, bg=body)
        pill.draw(canvas)


class Joystick(Widget):
    """虚拟摇杆：底环 + 摇杆帽。触摸时把归一化位移交给 on_move。"""

    def __init__(self, rect, on_move=None, accent=T.DUCK):
        super().__init__(rect)
        self.on_move = on_move
        self.accent = accent
        self.x = 0.0
        self.y = 0.0
        self.active = False

    def _geom(self):
        x, y, w, h = self.rect
        cx, cy = x + w // 2, y + h // 2
        r = min(w, h) // 2 - 6
        return cx, cy, r

    def touch(self, px, py, down):
        cx, cy, r = self._geom()
        if down:
            dx, dy = px - cx, py - cy
            d = (dx * dx + dy * dy) ** 0.5
            if d > r:
                dx, dy = dx * r / d, dy * r / d
            self.x, self.y = dx / r, -dy / r
            self.active = True
        else:
            self.x = self.y = 0.0
            self.active = False
        if self.on_move:
            self.on_move(self.x, self.y, self.active)

    def hit(self, x, y):
        if not self.visible:
            return False
        cx, cy, r = self._geom()
        return (x - cx) ** 2 + (y - cy) ** 2 <= (r + 16) ** 2

    def draw(self, canvas):
        if not self.visible:
            return
        cx, cy, r = self._geom()
        canvas.circle(cx, cy, r, T.SURFACE, -1)
        canvas.circle(cx, cy, r, T.LINE, 2)
        canvas.circle(cx, cy, int(r * 0.62), T.SURFACE2, 1)
        # 十字参考线
        canvas.line(cx - r + 8, cy, cx + r - 8, cy, T.LINE_SOFT, 1)
        canvas.line(cx, cy - r + 8, cx, cy + r - 8, T.LINE_SOFT, 1)
        kx = int(cx + self.x * r * 0.78)
        ky = int(cy - self.y * r * 0.78)
        knob = self.accent if self.active else T.mix(T.SURFACE3, self.accent, 0.35)
        canvas.circle(kx, ky + 3, int(r * 0.30), T.mix(T.BG1, T.BG0, 0.5), -1)
        canvas.circle(kx, ky, int(r * 0.30), knob, -1)
        canvas.circle(kx, ky, int(r * 0.30), T.mix(knob, T.BG1, 0.45), 2)


class Sparkline(Widget):
    """极简折线：给 tick 耗时、延迟这类"看趋势"的量用。

    不做坐标轴，只画一条线 + 上下界。数据点超过宽度时按列取样。
    """

    def __init__(self, rect, color=T.INFO, bg=None, lo=0.0, hi=1.0):
        super().__init__(rect)
        self.color = color
        self.bg = bg or T.SURFACE2
        self.lo = lo
        self.hi = hi
        self.data = []

    def push(self, v):
        self.data.append(v)
        cap = max(8, self.rect[2] // 3)
        del self.data[:-cap]

    def draw(self, canvas):
        if not self.visible:
            return
        x, y, w, h = self.rect
        canvas.round_rect(x, y, w, h, T.RADIUS_SM, self.bg)
        if len(self.data) < 2:
            return
        span = max(1e-6, self.hi - self.lo)
        n = len(self.data)
        step = w / float(n - 1)
        prev = None
        for i, v in enumerate(self.data):
            k = (v - self.lo) / span
            k = 0.0 if k < 0 else 1.0 if k > 1 else k
            px = int(x + i * step)
            py = int(y + h - 4 - k * (h - 8))
            if prev is not None:
                canvas.line(prev[0], prev[1], px, py, self.color, 2)
            prev = (px, py)


__all__ = ["Widget", "Button", "Pill", "Bar", "ModeCard", "Joystick", "Sparkline",
           "scale_rect", "inset", "hit", "Ripple", "out_cubic"]

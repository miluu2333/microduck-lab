"""动效：缓动、补间、涟漪、按压回弹。

所有动效都是**时间驱动**而不是帧驱动：update(dt) 用真实经过的秒数推进，
所以掉帧只会让动画变卡，不会让它变慢——这在 CPU 被 50 Hz 环抢占的板子上很关键。

成本控制：动画只改几个数字，真正的重绘由 UI 主循环按帧率上限做。
"""

import math
import time


# ---------------------------------------------------------------- 缓动
def linear(t):
    return t


def out_cubic(t):
    t = 1.0 - t
    return 1.0 - t * t * t


def in_cubic(t):
    return t * t * t


def in_out_cubic(t):
    return 4 * t * t * t if t < 0.5 else 1 - pow(-2 * t + 2, 3) / 2


def out_quint(t):
    t = 1.0 - t
    return 1.0 - t * t * t * t * t


def out_back(t, s=1.70158):
    t -= 1.0
    return t * t * ((s + 1) * t + s) + 1.0


def out_elastic(t):
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    c4 = 2 * math.pi / 3
    return pow(2, -10 * t) * math.sin((t * 10 - 0.75) * c4) + 1.0


EASE = {
    "linear": linear,
    "out": out_cubic,
    "in": in_cubic,
    "inout": in_out_cubic,
    "quint": out_quint,
    "back": out_back,
    "elastic": out_elastic,
}


# ---------------------------------------------------------------- 补间
class Tween:
    """一个数值从 a 到 b。"""

    __slots__ = ("start", "end", "duration", "ease", "delay", "_t", "value", "done")

    def __init__(self, start, end, duration, ease="out", delay=0.0):
        self.start = float(start)
        self.end = float(end)
        self.duration = max(1e-3, float(duration))
        self.ease = EASE.get(ease, out_cubic) if isinstance(ease, str) else ease
        self.delay = float(delay)
        self._t = -self.delay
        self.value = self.start
        self.done = False

    def update(self, dt):
        if self.done:
            return self.value
        self._t += dt
        if self._t < 0:
            return self.value
        k = self._t / self.duration
        if k >= 1.0:
            self.value = self.end
            self.done = True
            return self.value
        self.value = self.start + (self.end - self.start) * self.ease(k)
        return self.value

    def finish(self):
        self.value = self.end
        self.done = True
        return self.value


class Animator:
    """补间容器。busy 为 False 时 UI 可以降帧甚至不重绘。"""

    def __init__(self):
        self._items = []

    def add(self, tween):
        self._items.append(tween)
        return tween

    def to(self, start, end, duration, ease="out", delay=0.0):
        return self.add(Tween(start, end, duration, ease, delay))

    def update(self, dt):
        alive = []
        for item in self._items:
            item.update(dt)
            if not item.done:
                alive.append(item)
        self._items = alive
        return bool(alive)

    def finish_all(self):
        for item in self._items:
            item.finish()
        self._items = []

    @property
    def busy(self):
        return bool(self._items)


# ---------------------------------------------------------------- 涟漪
class Ripple:
    """点击涟漪：从触点扩散的圆环，颜色朝底色插值（代替 alpha）。

    画法是"外环 + 内填充"两圈：外环用强调色，内填充用强调色朝底色淡化的版本，
    半径随时间扩大、颜色随时间淡出，最后收敛成底色——不需要任何透明合成。
    """

    __slots__ = ("x", "y", "t", "duration", "color", "bg", "max_r", "width")

    def __init__(self, x, y, color, bg, max_r=58, duration=0.45, width=3):
        self.x = x
        self.y = y
        self.t = 0.0
        self.duration = duration
        self.color = color
        self.bg = bg
        self.max_r = max_r
        self.width = width

    def update(self, dt):
        self.t += dt
        return self.t < self.duration

    @property
    def done(self):
        return self.t >= self.duration

    def draw(self, canvas):
        k = min(1.0, self.t / self.duration)
        r = self.max_r * out_cubic(k)
        if r < 1:
            return
        # 环：先亮后淡
        ring = _mix(self.bg, self.color, (1.0 - k) ** 1.5)
        canvas.circle(self.x, self.y, r, ring, max(1, int(self.width * (1 - 0.5 * k))))
        # 内圈：更淡的一层填充，营造"水波"而不是"线框"
        fill = _mix(self.bg, self.color, 0.16 * (1.0 - k) ** 2)
        if fill != self.bg:
            canvas.circle(self.x, self.y, max(1, int(r * 0.72)), fill, -1)


def _mix(a, b, t):
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return (int(a[0] + (b[0] - a[0]) * t),
            int(a[1] + (b[1] - a[1]) * t),
            int(a[2] + (b[2] - a[2]) * t))


# ---------------------------------------------------------------- 按压
class Press:
    """按钮按压：按下瞬间缩到 0.96，松开回弹到 1.0（带一点过冲）。"""

    def __init__(self):
        self._value = 1.0
        self._target = 1.0
        self._vel = 0.0

    def down(self):
        self._target = 0.955

    def up(self):
        self._target = 1.0

    def update(self, dt):
        # 临界阻尼弹簧，dt 大时也不会炸
        stiffness, damping = 320.0, 26.0
        step = min(dt, 0.05)
        acc = (self._target - self._value) * stiffness - self._vel * damping
        self._vel += acc * step
        self._value += self._vel * step
        return self._value

    @property
    def value(self):
        return self._value

    @property
    def busy(self):
        return abs(self._target - self._value) > 0.002 or abs(self._vel) > 0.01


def ease(name, t):
    fn = EASE.get(name, out_cubic) if isinstance(name, str) else name
    return fn(max(0.0, min(1.0, t)))


__all__ = ["EASE", "Tween", "Animator", "Ripple", "Press", "ease",
           "linear", "out_cubic", "in_cubic", "in_out_cubic", "out_quint",
           "out_back", "out_elastic", "time"]

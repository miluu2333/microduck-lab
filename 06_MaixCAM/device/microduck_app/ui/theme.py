"""视觉主题：颜色、字号、间距。

配色思路：深墨蓝底 + 鸭子黄主色 + 喙橙点缀。三种模式各有一个识别色，
在首页卡片和运行页里贯穿使用，切换模式时一眼能看出自己在哪个模式。

**全部是纯色。** 没有渐变、没有半透明——板子上 draw_rect 没有 alpha，
任何"渐变/透明"都要靠每帧 numpy 合成，会直接抢 50 Hz 环的 CPU。
需要"淡"的时候用 mix() 把颜色朝底色插值，视觉上等价。
"""

# ---------------------------------------------------------------- 基础色
BG0 = (9, 13, 22)          # 最深，开场动画黑场
BG1 = (14, 20, 32)         # 应用背景
SURFACE = (22, 31, 48)     # 卡片
SURFACE2 = (30, 41, 62)    # 卡片上的次级块
SURFACE3 = (40, 54, 80)    # 按下态 / 高亮块
LINE = (48, 63, 92)        # 分隔线、描边
LINE_SOFT = (36, 48, 72)

TEXT = (233, 239, 249)
TEXT_DIM = (150, 167, 194)
TEXT_MUTE = (98, 115, 142)

# ---------------------------------------------------------------- 品牌色
DUCK = (255, 200, 61)      # 鸭子黄 —— 主色 / 遥控模式
BEAK = (255, 138, 61)      # 喙橙 —— 强调、警告过渡
EYE = (24, 30, 44)         # 眼珠

# ---------------------------------------------------------------- 语义色
OK = (52, 211, 153)
INFO = (129, 161, 255)
WARN = (251, 191, 36)
DANGER = (255, 84, 92)
DANGER_DEEP = (120, 26, 34)

# ---------------------------------------------------------------- 模式色
MODE_COLORS = {
    "remote": DUCK,
    "vla": INFO,
    "vision": OK,
}

# ---------------------------------------------------------------- 字号
# 板子上是 SourceHanSansCN，PC 预览是微软雅黑，字宽略有差异，
# 所以所有文字定位都用 anchor + 实测宽度，不要写死像素。
FONTS = {
    "hero": 46,
    "h1": 30,
    "h2": 24,
    "body": 19,
    "small": 16,
    "tiny": 13,
    "num": 26,
}

# ---------------------------------------------------------------- 间距
PAD = 16
GAP = 12
RADIUS = 14
RADIUS_SM = 9
STATUS_H = 40
NAV_H = 56


def mix(a, b, t):
    """颜色插值：t=0 得到 a，t=1 得到 b。用来代替 alpha。"""
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return (int(a[0] + (b[0] - a[0]) * t),
            int(a[1] + (b[1] - a[1]) * t),
            int(a[2] + (b[2] - a[2]) * t))


def fade(color, bg, alpha):
    """把 color 以 alpha 的不透明度"叠"在 bg 上。"""
    return mix(bg, color, alpha)


def mode_color(mode_id, fallback=DUCK):
    key = getattr(mode_id, "value", mode_id)
    return MODE_COLORS.get(key, fallback)


__all__ = ["BG0", "BG1", "SURFACE", "SURFACE2", "SURFACE3", "LINE", "LINE_SOFT",
           "TEXT", "TEXT_DIM", "TEXT_MUTE", "DUCK", "BEAK", "EYE",
           "OK", "INFO", "WARN", "DANGER", "DANGER_DEEP", "MODE_COLORS",
           "FONTS", "PAD", "GAP", "RADIUS", "RADIUS_SM", "STATUS_H", "NAV_H",
           "mix", "fade", "mode_color"]

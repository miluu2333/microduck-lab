"""生成 UI 素材：应用图标、吉祥物（多尺寸）、模式图标、状态图标。

为什么用脚本生成而不是手绘 PNG：
  * 板子上 `draw_image` **没有 alpha**，所以每张素材都必须把背景色烤进去。
    脚本能保证"素材底色 == 它要贴上去的那块面的颜色"，手绘很容易对不上。
  * 吉祥物需要 7 个尺寸（开场动画用"换尺寸"模拟缩放，板子上没有廉价的缩放）。
  * 全部 4× 超采样后缩小，得到抗锯齿边缘——板子的 draw_circle 是 8 邻域不抗锯齿的，
    靠预渲染素材才能把边缘做干净。

用法：
    python tools/make_assets.py                 # 生成到 ../assets 与 ../icon.png
    python tools/make_assets.py --icons-only    # 只重做应用图标
"""

import argparse
import math
import os

from PIL import Image, ImageDraw, ImageFilter

SS = 4                      # 超采样倍数
HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(HERE)
ASSETS = os.path.join(APP_DIR, "assets")

# 与 ui/theme.py 保持一致（这里不 import，避免在没装 PIL 的板子上跑）
BG0 = (9, 13, 22)
BG1 = (14, 20, 32)
SURFACE = (22, 31, 48)
SURFACE2 = (30, 41, 62)
DUCK = (255, 200, 61)
DUCK_SHADE = (232, 168, 32)
BEAK = (255, 138, 61)
EYE = (24, 30, 44)
WHITE = (255, 255, 255)
INFO = (129, 161, 255)
OK = (52, 211, 153)
TEXT_DIM = (150, 167, 194)


# ---------------------------------------------------------------- 工具
def new(size, bg):
    return Image.new("RGB", (size * SS, size * SS), bg)


def done(img, size):
    return img.resize((size, size), Image.LANCZOS)


def ellipse(d, cx, cy, rx, ry, fill):
    d.ellipse([(cx - rx) * SS, (cy - ry) * SS, (cx + rx) * SS, (cy + ry) * SS],
              fill=fill)


def poly(d, pts, fill):
    d.polygon([(x * SS, y * SS) for x, y in pts], fill=fill)


def line(d, pts, fill, width):
    d.line([(x * SS, y * SS) for x, y in pts], fill=fill, width=int(width * SS),
           joint="curve")


def rrect(d, x, y, w, h, r, fill):
    d.rounded_rectangle([x * SS, y * SS, (x + w) * SS, (y + h) * SS],
                        radius=r * SS, fill=fill)


def arc(d, cx, cy, r, start, end, fill, width):
    d.arc([(cx - r) * SS, (cy - r) * SS, (cx + r) * SS, (cy + r) * SS],
          start, end, fill=fill, width=int(width * SS))


def ellipse_stroke(d, cx, cy, rx, ry, color, width):
    d.ellipse([(cx - rx) * SS, (cy - ry) * SS, (cx + rx) * SS, (cy + ry) * SS],
              outline=color, width=max(1, int(width * SS)))


# ---------------------------------------------------------------- 鸭子
def _duck(d, s, ox=0.0, oy=0.0, body=DUCK, shade=DUCK_SHADE, beak=BEAK, eye=EYE,
          shadow=None):
    """把鸭子画到已超采样的画布上。s = 100 设计单位对应的像素数。"""
    def X(v):
        return ox + v * s

    def Y(v):
        return oy + v * s

    if shadow is not None:
        ellipse(d, X(50), Y(89), 30 * s, 5.5 * s, shadow)

    # 身体
    ellipse(d, X(46), Y(62), 30 * s, 23 * s, body)
    # 尾巴
    poly(d, [(X(19), Y(57)), (X(7), Y(43)), (X(27), Y(50))], body)
    # 翅膀（深一档的黄色，给身体一点体积）
    ellipse(d, X(40), Y(64), 17 * s, 12 * s, shade)
    # 头
    ellipse(d, X(64), Y(34), 19 * s, 18 * s, body)
    # 喙
    poly(d, [(X(79), Y(29)), (X(97), Y(35)), (X(79), Y(41))], beak)
    poly(d, [(X(79), Y(36)), (X(92), Y(36)), (X(79), Y(41))],
         _mix(beak, (0, 0, 0), 0.18))
    # 眼睛 + 高光
    ellipse(d, X(69), Y(30), 4.2 * s, 4.2 * s, eye)
    ellipse(d, X(70.4), Y(28.8), 1.5 * s, 1.5 * s, WHITE)
    # 脚
    poly(d, [(X(40), Y(82)), (X(30), Y(91)), (X(44), Y(91))], beak)
    poly(d, [(X(56), Y(82)), (X(48), Y(91)), (X(62), Y(91))], beak)


def draw_duck(size, bg, shadow=True):
    """一只朝右的小鸭子，输出 size×size，底色为 bg（板子上没有 alpha，必须烤进去）。"""
    img = new(size, bg)
    d = ImageDraw.Draw(img)
    _duck(d, size / 100.0, shadow=_mix(bg, (0, 0, 0), 0.35) if shadow else None)
    return done(img, size)


def _mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


# ---------------------------------------------------------------- 应用图标
def make_app_icon(size=256):
    """应用图标：深色圆角底 + 居中的鸭子 + 脚下两道水纹。

    128×128 是设备上实际显示的尺寸，256 留给商店/文档用。
    """
    img = new(size, BG0)
    d = ImageDraw.Draw(img)
    s = size / 100.0

    # 圆角底板：外圈略亮，形成一圈很轻的描边
    rrect(d, 0, 0, 100 * s, 100 * s, 24 * s, SURFACE2)
    rrect(d, 3.5 * s, 3.5 * s, 93 * s, 93 * s, 21 * s, BG1)

    # 鸭子：占图标宽度的 78%，略偏上，给水纹留位置
    scale = 0.78
    ox = (100 - 100 * scale) / 2.0 * s
    oy = 9 * s
    _duck(d, s * scale, ox, oy, shadow=_mix(BG1, (0, 0, 0), 0.45))

    # 脚下两道水纹（描边椭圆，不是实心）
    for ry, rx, k, wdt in ((79, 30, 0.42, 2.4), (87, 39, 0.22, 2.0)):
        ellipse_stroke(d, 50 * s, ry * s, rx * s, 4.2 * s,
                       _mix(BG1, DUCK, k), wdt * s)

    return done(img, size)


# ---------------------------------------------------------------- 模式图标
def make_icon_remote(size=64, bg=SURFACE, fg=DUCK):
    """遥控：摇杆 + 信号弧。"""
    img = new(size, bg)
    d = ImageDraw.Draw(img)
    s = size / 100.0
    ellipse(d, 50 * s, 56 * s, 26 * s, 26 * s, _mix(bg, fg, 0.20))
    ellipse(d, 50 * s, 56 * s, 26 * s, 26 * s, fg)
    ellipse(d, 50 * s, 56 * s, 20 * s, 20 * s, bg)
    ellipse(d, 50 * s, 56 * s, 9 * s, 9 * s, fg)
    for i, r in enumerate((30, 38, 46)):
        arc(d, 50 * s, 56 * s, r * s, 200, 340, _mix(bg, fg, 0.55 - i * 0.14), 3.2)
    return done(img, size)


def make_icon_vla(size=64, bg=SURFACE, fg=INFO):
    """VLA：云端推理 —— 上方一朵云，下方一上一下两支箭头（图像上行、意图下行）。

    64 px 下"两个方块 + 双向箭头"糊成一团，所以改成"云 + 上下箭头"，
    三个大块面，缩小后仍然读得出来。
    """
    img = new(size, bg)
    d = ImageDraw.Draw(img)
    s = size / 100.0
    dim = _mix(bg, fg, 0.55)

    # 云
    ellipse(d, 36 * s, 40 * s, 13 * s, 13 * s, fg)
    ellipse(d, 52 * s, 32 * s, 17 * s, 17 * s, fg)
    ellipse(d, 68 * s, 41 * s, 12 * s, 12 * s, fg)
    rrect(d, 26 * s, 38 * s, 52 * s, 16 * s, 8 * s, fg)

    # 上行箭头（推流）
    line(d, [(36 * s, 88 * s), (36 * s, 62 * s)], fg, 6.0)
    poly(d, [(24 * s, 68 * s), (36 * s, 54 * s), (48 * s, 68 * s)], fg)
    # 下行箭头（意图）
    line(d, [(66 * s, 56 * s), (66 * s, 82 * s)], dim, 6.0)
    poly(d, [(54 * s, 76 * s), (66 * s, 90 * s), (78 * s, 76 * s)], dim)
    return done(img, size)


def make_icon_vision(size=64, bg=SURFACE, fg=OK):
    """内置视觉：取景框 + 目标点。"""
    img = new(size, bg)
    d = ImageDraw.Draw(img)
    s = size / 100.0
    t = 4.2 * s
    for cx, cy, sx, sy in ((22, 22, 1, 1), (78, 22, -1, 1),
                           (22, 78, 1, -1), (78, 78, -1, -1)):
        line(d, [(cx * s, cy * s), ((cx + 20 * sx) * s, cy * s)], fg, t)
        line(d, [(cx * s, cy * s), (cx * s, (cy + 20 * sy) * s)], fg, t)
    ellipse(d, 50 * s, 50 * s, 13 * s, 13 * s, fg)
    ellipse(d, 50 * s, 50 * s, 6 * s, 6 * s, bg)
    line(d, [(50 * s, 14 * s), (50 * s, 30 * s)], _mix(bg, fg, 0.5), 2.6)
    line(d, [(50 * s, 70 * s), (50 * s, 86 * s)], _mix(bg, fg, 0.5), 2.6)
    return done(img, size)


def make_icon_gear(size=32, bg=SURFACE, fg=TEXT_DIM):
    img = new(size, bg)
    d = ImageDraw.Draw(img)
    s = size / 100.0
    for i in range(8):
        a = i * math.pi / 4
        ellipse(d, (50 + 30 * math.cos(a)) * s, (50 + 30 * math.sin(a)) * s,
                11 * s, 11 * s, fg)
    ellipse(d, 50 * s, 50 * s, 30 * s, 30 * s, fg)
    ellipse(d, 50 * s, 50 * s, 13 * s, 13 * s, bg)
    return done(img, size)


def make_icon_pulse(size=32, bg=SURFACE, fg=TEXT_DIM):
    """自检：一段心电波形。32 px 下线宽要细，不然会糊成一坨。"""
    img = new(size, bg)
    d = ImageDraw.Draw(img)
    s = size / 100.0
    pts = [(8, 54), (30, 54), (40, 24), (52, 78), (62, 44), (70, 54), (92, 54)]
    line(d, [(x * s, y * s) for x, y in pts], fg, 4.6)
    return done(img, size)


def make_icon_exit(size=32, bg=SURFACE, fg=TEXT_DIM):
    img = new(size, bg)
    d = ImageDraw.Draw(img)
    s = size / 100.0
    rrect(d, 12 * s, 26 * s, 40 * s, 48 * s, 7 * s, fg)
    rrect(d, 19 * s, 33 * s, 26 * s, 34 * s, 4 * s, bg)
    poly(d, [(62 * s, 34 * s), (88 * s, 50 * s), (62 * s, 66 * s)], fg)
    rrect(d, 54 * s, 44 * s, 14 * s, 12 * s, 3 * s, fg)
    return done(img, size)


def make_icon_back(size=32, bg=SURFACE, fg=TEXT_DIM):
    img = new(size, bg)
    d = ImageDraw.Draw(img)
    s = size / 100.0
    line(d, [(70 * s, 50 * s), (30 * s, 50 * s)], fg, 8)
    poly(d, [(34 * s, 28 * s), (12 * s, 50 * s), (34 * s, 72 * s)], fg)
    return done(img, size)


MASCOT_SIZES = (40, 56, 72, 88, 104, 120, 136, 160, 184, 208)

# ---------------------------------------------------------------- 主流程
def build(icons_only=False):
    os.makedirs(ASSETS, exist_ok=True)
    written = []

    def put(name, img):
        path = os.path.join(ASSETS, name)
        img.save(path)
        written.append((name, img.size))

    if not icons_only:
        # 吉祥物按"贴在哪种底色上"分两套：板子上 draw_image 没有 alpha，
        # 底色必须烤进素材，否则会带出一块明显的方框。
        for s in MASCOT_SIZES:
            put(f"mascot0_{s}.png", draw_duck(s, BG0))     # 开场动画（BG0）
            put(f"mascot1_{s}.png", draw_duck(s, BG1))     # 首页 hero（BG1）
        put("ic_remote.png", make_icon_remote(64, SURFACE))
        put("ic_vla.png", make_icon_vla(64, SURFACE))
        put("ic_vision.png", make_icon_vision(64, SURFACE))
        put("ic_gear.png", make_icon_gear(32, SURFACE))
        put("ic_pulse.png", make_icon_pulse(32, SURFACE))
        put("ic_exit.png", make_icon_exit(32, SURFACE))
        put("ic_back.png", make_icon_back(32, SURFACE))

    icon256 = make_app_icon(256)
    icon256.save(os.path.join(APP_DIR, "icon_256.png"))
    written.append(("icon_256.png", icon256.size))
    icon128 = icon256.resize((128, 128), Image.LANCZOS)
    icon128.save(os.path.join(APP_DIR, "icon.png"))
    written.append(("icon.png", icon128.size))

    for name, size in written:
        print(f"  {name:20s} {size[0]}x{size[1]}")
    print(f"共 {len(written)} 个素材 -> {ASSETS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icons-only", action="store_true")
    build(parser.parse_args().icons_only)

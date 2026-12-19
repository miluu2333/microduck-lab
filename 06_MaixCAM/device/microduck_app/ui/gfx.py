"""画布抽象：同一套 UI 代码，板子上跑 maix.image，PC 上跑 PIL。

为什么需要这一层
----------------
1. **板子上没有 alpha。** `maix.image.Image.draw_rect / draw_circle / draw_image`
   都没有透明度参数（API 文档里只有 `blend(other, alpha:int)` 这一个混合入口，
   而且方向语义不够明确）。所以本 UI **不使用半透明**，所有"淡入淡出"都靠
   颜色插值（把前景色朝背景色 lerp）实现——在纯色卡片上效果等价，成本接近零。
2. **板子上不能每帧分配。** 256 MB 内存 + 50 Hz 环在旁边跑，
   `image.Image(w, h)` 每帧新建会 churn。Canvas 持有一块常驻缓冲，只重绘。
3. **能在 PC 上看效果。** 没有板子也能用 `tools/preview.py` 出图，
   不用每次改个圆角都刷机。

两个后端的语义对齐（这是本文件的价值所在，改动时请同步维护）：
  * 坐标原点在左上，x 右 y 下；
  * thickness = -1 表示实心；
  * `text()` 的 anchor 支持 l/c/r + t/m/b；
  * `image()` 是**不透明拷贝**——素材必须把背景色烤进去（见 tools/make_assets.py）。
"""

import os

try:                                    # 板子
    from maix import image as _maix_image
    _HAVE_MAIX = True
except Exception:                       # noqa: BLE001 - PC / CI
    _maix_image = None
    _HAVE_MAIX = False

try:                                    # PC 预览
    from PIL import Image as _PilImage, ImageDraw as _PilDraw, ImageFont as _PilFont
    _HAVE_PIL = True
except Exception:                       # noqa: BLE001
    _PilImage = _PilDraw = _PilFont = None
    _HAVE_PIL = False


DEVICE_FONT = "/maixapp/share/font/SourceHanSansCN-Regular.otf"
PC_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/Deng.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)


def _rgb(color):
    return (int(color[0]), int(color[1]), int(color[2]))


class Canvas:
    """一块可复用的绘图缓冲。"""

    def __init__(self, width, height, backend=None):
        self.width = int(width)
        self.height = int(height)
        self.backend = backend or ("maix" if _HAVE_MAIX else "pil")
        self._fonts = {}
        self._sprites = {}
        if self.backend == "maix":
            if not _HAVE_MAIX:
                raise RuntimeError("maix.image 不可用，请用 backend='pil'")
            self._img = _maix_image.Image(self.width, self.height)
            self._color = lambda c: _maix_image.Color.from_rgb(*_rgb(c))
        else:
            if not _HAVE_PIL:
                raise RuntimeError("PIL 不可用，请先 pip install pillow")
            self._img = _PilImage.new("RGB", (self.width, self.height), (0, 0, 0))
            self._draw = _PilDraw.Draw(self._img)
            self._color = _rgb

    # ------------------------------------------------------------ 字体
    def load_font(self, name, size):
        """注册一个字号。板子上走 image.load_font，PC 上走 truetype。"""
        self._fonts[name] = size
        if self.backend == "maix":
            path = DEVICE_FONT
            if not os.path.exists(path):
                return False
            _maix_image.load_font(name, path, int(size))
            return True
        path = next((p for p in PC_FONT_CANDIDATES if os.path.exists(p)), None)
        self._pil_fonts = getattr(self, "_pil_fonts", {})
        self._pil_fonts[name] = (_PilFont.truetype(path, int(size)) if path
                                 else _PilFont.load_default())
        return path is not None

    def _font(self, name):
        table = getattr(self, "_pil_fonts", {})
        return table.get(name) or table.get("body")

    # ------------------------------------------------------------ 基础图元
    def fill(self, color):
        self.rect(0, 0, self.width, self.height, color, -1)

    def rect(self, x, y, w, h, color, thickness=-1):
        x, y, w, h = int(x), int(y), int(w), int(h)
        if w <= 0 or h <= 0:
            return
        if self.backend == "maix":
            self._img.draw_rect(x, y, w, h, self._color(color), thickness)
        else:
            if thickness < 0:
                self._draw.rectangle([x, y, x + w - 1, y + h - 1], fill=_rgb(color))
            else:
                self._draw.rectangle([x, y, x + w - 1, y + h - 1],
                                     outline=_rgb(color), width=int(thickness))

    def round_rect(self, x, y, w, h, r, color):
        """实心圆角矩形。两个后端都没有原语，用 2 矩形 + 4 圆拼出来。"""
        x, y, w, h = int(x), int(y), int(w), int(h)
        r = int(max(0, min(r, w // 2, h // 2)))
        if w <= 0 or h <= 0:
            return
        if r == 0:
            self.rect(x, y, w, h, color, -1)
            return
        self.rect(x + r, y, w - 2 * r, h, color, -1)
        self.rect(x, y + r, r, h - 2 * r, color, -1)
        self.rect(x + w - r, y + r, r, h - 2 * r, color, -1)
        for cx, cy in ((x + r, y + r), (x + w - r - 1, y + r),
                       (x + r, y + h - r - 1), (x + w - r - 1, y + h - r - 1)):
            self.circle(cx, cy, r, color, -1)

    def round_rect_stroke(self, x, y, w, h, r, color, thickness, bg):
        """圆角描边：外圈实心 + 内圈实心。bg 必须是它下面的实际底色。"""
        self.round_rect(x, y, w, h, r, color)
        t = int(thickness)
        self.round_rect(x + t, y + t, w - 2 * t, h - 2 * t, max(0, r - t), bg)

    def circle(self, cx, cy, r, color, thickness=-1):
        cx, cy, r = int(cx), int(cy), int(r)
        if r <= 0:
            return
        if self.backend == "maix":
            self._img.draw_circle(cx, cy, r, self._color(color), thickness)
        else:
            box = [cx - r, cy - r, cx + r, cy + r]
            if thickness < 0:
                self._draw.ellipse(box, fill=_rgb(color))
            else:
                self._draw.ellipse(box, outline=_rgb(color), width=int(thickness))

    def ellipse(self, cx, cy, a, b, color, thickness=-1):
        cx, cy, a, b = int(cx), int(cy), int(a), int(b)
        if a <= 0 or b <= 0:
            return
        if self.backend == "maix":
            self._img.draw_ellipse(cx, cy, a, b, 0, 0, 360,
                                   self._color(color), thickness)
        else:
            box = [cx - a, cy - b, cx + a, cy + b]
            if thickness < 0:
                self._draw.ellipse(box, fill=_rgb(color))
            else:
                self._draw.ellipse(box, outline=_rgb(color), width=int(thickness))

    def arc(self, cx, cy, r, start, end, color, thickness=2):
        """角度制，0° 在 3 点钟方向，顺时针。"""
        if self.backend == "maix":
            self._img.draw_ellipse(int(cx), int(cy), int(r), int(r), 0,
                                   float(start), float(end),
                                   self._color(color), int(thickness))
        else:
            box = [cx - r, cy - r, cx + r, cy + r]
            self._draw.arc(box, start, end, fill=_rgb(color), width=int(thickness))

    def line(self, x1, y1, x2, y2, color, thickness=1):
        if self.backend == "maix":
            self._img.draw_line(int(x1), int(y1), int(x2), int(y2),
                                self._color(color), int(thickness))
        else:
            self._draw.line([x1, y1, x2, y2], fill=_rgb(color), width=int(thickness))

    def poly(self, points, color):
        """实心多边形（箭头、指针用）。"""
        if len(points) < 3:
            return
        if self.backend == "maix":
            # maix 没有 fillPoly：用 draw_edges 的填充模式
            self._img.draw_edges([[int(px), int(py)] for px, py in points],
                                 self._color(color), 0, 1, True)
        else:
            self._draw.polygon([(int(px), int(py)) for px, py in points],
                               fill=_rgb(color))

    # ------------------------------------------------------------ 文本
    def text_size(self, s, font="body", scale=1.0):
        if self.backend == "maix":
            size = _maix_image.string_size(s, scale, -1, font)
            return int(size.width()), int(size.height())
        f = self._font(font)
        if f is None:
            return (int(len(s) * 8 * scale), int(16 * scale))
        box = f.getbbox(s)
        return (int((box[2] - box[0]) * scale), int((box[3] - box[1]) * scale))

    def text(self, x, y, s, color, font="body", scale=1.0, anchor="lt"):
        """anchor: 水平 l/c/r + 垂直 t/m/b。"""
        if not s:
            return
        w, h = self.text_size(s, font, scale)
        if anchor[0] == "c":
            x -= w // 2
        elif anchor[0] == "r":
            x -= w
        if anchor[1] == "m":
            y -= h // 2
        elif anchor[1] == "b":
            y -= h
        x, y = int(x), int(y)
        if self.backend == "maix":
            # wrap=False 很重要：默认 True 会按宽度折行，把标签挤成两行
            self._img.draw_string(x, y, s, self._color(color), scale, -1,
                                  False, 4, font)
        else:
            f = self._font(font)
            if f is None:
                return
            if scale != 1.0:
                f2 = self._pil_fonts.get(font)
                f = f2
            self._draw.text((x, y), s, fill=_rgb(color), font=f)

    # ------------------------------------------------------------ 位图
    def load_sprite(self, name, path):
        if not os.path.exists(path):
            return False
        if self.backend == "maix":
            self._sprites[name] = _maix_image.load(path)
        else:
            self._sprites[name] = _PilImage.open(path).convert("RGB")
        return True

    def sprite_size(self, name):
        sp = self._sprites.get(name)
        if sp is None:
            return (0, 0)
        if self.backend == "maix":
            return int(sp.width()), int(sp.height())
        return sp.size

    def sprite(self, name, x, y):
        sp = self._sprites.get(name)
        if sp is None:
            return
        if self.backend == "maix":
            self._img.draw_image(int(x), int(y), sp)
        else:
            self._img.paste(sp, (int(x), int(y)))

    def blit(self, other, x, y):
        """把另一块画布整块拷过来（切屏特效用）。

        偏移会是负数（推屏），而 maix 的 draw_image 不保证会裁剪，
        所以这里自己做交集裁剪：先 crop 源图，再按裁剪后的坐标贴。
        """
        x, y = int(x), int(y)
        sw, sh = other.width, other.height
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(self.width, x + sw), min(self.height, y + sh)
        if x1 <= x0 or y1 <= y0:
            return
        if (x0, y0, x1, y1) == (x, y, x + sw, y + sh):
            src = other.raw()
        else:
            if self.backend == "maix":
                src = other.raw().crop(x0 - x, y0 - y, x1 - x0, y1 - y0)
            else:
                src = other.raw().crop((x0 - x, y0 - y, x1 - x, y1 - y))
        if self.backend == "maix":
            self._img.draw_image(x0, y0, src)
        else:
            self._img.paste(src, (x0, y0))

    def raw(self):
        return self._img

    def save(self, path):
        if self.backend == "maix":
            self._img.save(path)
        else:
            self._img.save(path)


def make_canvas(width, height, backend=None):
    return Canvas(width, height, backend)


__all__ = ["Canvas", "make_canvas", "DEVICE_FONT", "PC_FONT_CANDIDATES"]

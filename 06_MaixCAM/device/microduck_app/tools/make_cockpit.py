"""Pre-render touchscreen artwork at 3x so type and curves stay crisp on device."""

from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "cockpit"
S = 3
PAPER, WHITE, INK = "#F6F4EF", "#FFFEFA", "#272941"
VIOLET, SOFT, EDGE, MUTED = "#544791", "#E8E5F2", "#DCD9D4", "#655F70"
DARK, HAZE, LIGHT, APRICOT = "#40376D", "#63598C", "#BBB0EB", "#F3AB79"
MODES = [
    ("remote", "手机遥控"),
    ("vla", "电脑 VLA"),
    ("vision", "色块跟踪"),
    ("voice", "声控行走"),
    ("track", "巡线"),
]


@lru_cache(None)
def font(size, family):
    name = {
        "zh": "msyh.ttc",
        "bold": "msyhbd.ttc",
        "roman": "georgia.ttf",
        "italic": "georgiai.ttf",
    }[family]
    return ImageFont.truetype("C:/Windows/Fonts/" + name, round(size * S))


class Art:
    def __init__(self, w=368, h=552, bg=PAPER):
        self.image = Image.new("RGB", (w * S, h * S), bg)
        self.d = ImageDraw.Draw(self.image)

    def coords(self, pts):
        return tuple(round(v * S) for v in pts)

    def box(self, pts, r, fill, edge=None):
        self.d.rounded_rectangle(
            self.coords(pts), round(r * S), fill=fill, outline=edge, width=S
        )

    def oval(self, pts, fill, edge=None, width=1):
        self.d.ellipse(
            self.coords(pts), fill=fill, outline=edge, width=round(width * S)
        )

    def line(self, pts, col, width=1):
        self.d.line(
            self.coords(pts), fill=col, width=max(1, round(width * S)), joint="curve"
        )

    def poly(self, pts, col):
        self.d.polygon(self.coords(pts), fill=col)

    def text(self, x, y, s, size, color=INK, family="zh", anchor="lt"):
        self.d.text(
            self.coords((x, y)),
            s,
            font=font(size, family),
            fill=color,
            anchor=anchor,
            stroke_width=0,
        )

    def save(self, path, size=None):
        self.image.resize(
            size or (self.image.width // S, self.image.height // S),
            Image.Resampling.LANCZOS,
        ).save(path)


def mascot(a, x, y, k=1):
    """Side view of a biped with a camera visor and two jointed legs."""

    def pts(*v):
        return [x + n * k if i % 2 == 0 else y + n * k for i, n in enumerate(v)]

    def b(v, r, c):
        a.box(pts(*v), r * k, c)

    def o(v, c):
        a.oval(pts(*v), c)

    def l(v, c, w):
        a.line(pts(*v), c, w * k)

    def p(v, c):
        a.poly(pts(*v), c)

    o((19, 124, 131, 134), "#342D59")
    l((65, 85, 58, 104, 68, 120), "#A59BC2", 6)
    b((57, 117, 78, 124), 3, "#BFB6D2")
    l((85, 85, 91, 106, 84, 124), "#D8CFEA", 7)
    o((86, 101, 96, 111), "#7F759A")
    o((89, 104, 93, 108), WHITE)
    b((77, 121, 104, 129), 4, "#F2B486")
    p(
        (
            25,
            55,
            43,
            63,
            66,
            59,
            86,
            48,
            108,
            52,
            106,
            74,
            94,
            90,
            74,
            99,
            52,
            96,
            37,
            88,
            29,
            72,
        ),
        "#C8BDDB",
    )
    p(
        (25, 55, 43, 63, 66, 59, 86, 48, 102, 51, 97, 69, 77, 83, 54, 86, 36, 78),
        "#F2EDE4",
    )
    o((57, 69, 87, 96), "#A8A0BB")
    o((60, 70, 86, 93), "#E1DBE2")
    o((69, 78, 77, 86), "#615B79")
    l((72, 79, 75, 83), WHITE, 1)
    b((65, 18, 118, 64), 13, "#C5BBD4")
    b((67, 13, 119, 59), 13, "#F8F3E8")
    b((77, 21, 119, 43), 8, "#514B67")
    b((83, 24, 117, 40), 6, "#27273D")
    o((100, 26, 112, 38), "#8178A0")
    o((103, 28, 109, 35), "#CEC7EF")
    o((105, 28, 108, 31), WHITE)
    p((116, 43, 128, 44, 141, 50, 139, 54, 117, 54), "#E6A072")
    p((116, 43, 128, 44, 141, 50, 119, 50), "#FFD1A3")
    l((74, 16, 97, 16), WHITE, 1.3)
    o((72, 49, 75, 52), "#948C9C")


def symbol(a, key, x, y, k=1):
    def pt(*q):
        return [x + v * k if i % 2 == 0 else y + v * k for i, v in enumerate(q)]

    def line(v, c=VIOLET, w=1.8):
        a.line(pt(*v), c, w * k)

    def box(v, r, c, e=None):
        a.box(pt(*v), r * k, c, e)

    def dot(cx, cy, r, c):
        a.oval(pt(cx - r, cy - r, cx + r, cy + r), c)

    if key == "remote":
        box((1, 7, 42, 30), 8, WHITE, VIOLET)
        box((5, 25, 13, 29), 2, SOFT)
        line((9, 17, 19, 17))
        line((14, 12, 14, 22))
        dot(30, 17, 2.1, VIOLET)
        dot(35, 13, 1.9, "#BE704E")
    elif key == "vla":
        box((2, 4, 39, 28), 4, WHITE, VIOLET)
        line((20, 28, 20, 32, 28, 32))
        line((12, 32, 22, 32))
        line((8, 21, 14, 15, 19, 18, 28, 10), VIOLET, 1.4)
        dot(29, 10, 2.4, "#BE704E")
    elif key == "vision":
        for v in [
            (3, 14, 3, 6, 12, 6),
            (31, 6, 40, 6, 40, 14),
            (40, 23, 40, 30, 31, 30),
            (12, 30, 3, 30, 3, 23),
        ]:
            line(v)
        a.oval(pt(13, 10, 30, 27), WHITE, VIOLET)
        dot(21.5, 18.5, 4, VIOLET)
        dot(23, 17, 1.4, WHITE)
    elif key == "track":
        line((8, 29, 18, 6), VIOLET, 1.8)
        line((34, 29, 24, 6), VIOLET, 1.8)
        line((15, 21, 28, 21), "#BE704E", 1.8)
        dot(21, 21, 2, VIOLET)
    else:
        for i, h in enumerate([4, 10, 18, 11, 6, 14, 5]):
            dx = 4 + i * 5.5
            box(
                (dx, 18 - h / 2, dx + 2.6, 18 + h / 2),
                1.3,
                ("#BE704E" if i == 3 else VIOLET),
            )


def top(a):
    a.oval((20, 19, 29, 28), None, MUTED, 1.1)
    a.line((24.5, 17, 24.5, 23), PAPER, 3.8)
    a.line((24.5, 17, 24.5, 23), MUTED, 1.2)
    a.text(36, 16, "MICRO DUCK   /   控制台", 13, MUTED)


def chevron(a, x, y, col=MUTED):
    a.line((x, y - 3, x + 3, y, x, y + 3), col, 1.25)


def footer(a, left, right):
    a.box((20, 493, 222, 538), 14, INK)
    a.text(121, 515, left, 16, WHITE, "bold", "mm")
    a.box((232, 493, 348, 538), 14, WHITE, EDGE)
    a.text(290, 515, right, 16, INK, "zh", "mm")


def backdrop(a, bounds):
    a.box(bounds, 20, DARK)
    x, y, r, b = bounds
    for j in range(4):
        for i in range(8):
            dx = r - 13 - i * 6
            dy = y + 14 + j * 6
            a.oval((dx, dy, dx + 1, dy + 1), HAZE)


def home():
    a = Art()
    top(a)
    backdrop(a, (20, 46, 348, 214))
    a.text(39, 72, "Micro", 43, WHITE, "roman")
    a.text(39, 119, "Duck", 47, "#E5DDF9", "italic")
    a.line((41, 194, 67, 194), APRICOT, 2)
    mascot(a, 168, 54, 1.15)
    for i, (key, title) in enumerate(MODES):
        x = 20 + (i % 2) * 170
        y = 230 + (i // 2) * 83
        span = 328 if key == "track" else 158
        a.box((x, y, x + span, y + 73), 15, WHITE, EDGE)
        symbol(a, key, x + 11, y + 20, 0.77)
        chevron(a, x + span - 15, y + 37, "#85808A")
        a.text(x + 53, y + 36, title, 19, INK, "bold", "lm")
    footer(a, "设备与自检", "退出应用")
    a.save(ASSETS / "home.png")


def detail(key, title):
    a = Art()
    top(a)
    a.text(20, 56, title, 32, INK, "bold")
    # Mode illustration reads independently of incoming data; the readout is below.
    a.box((20, 112, 348, 220), 17, SOFT)
    for x in range(51, 329, 12):
        a.oval((x, 166, x + 1, 167), "#ACA4BB")
    a.box((143, 127, 225, 205), 17, "#F5F2F9")
    symbol(a, key, 153, 140, 1.5)
    a.box((20, 231, 348, 341), 15, WHITE, EDGE)
    a.text(
        37, 249, {"voice": "口令", "vision": "鸭头姿态"}.get(key, "速度指令"), 14, MUTED
    )
    a.text(37, 282, "等待收音" if key == "voice" else "等待输入", 23, INK, "bold")
    note = {
        "remote": "手机与鸭子连同一 Wi-Fi",
        "vla": "意图过期即停",
        "vision": "原地站立 · 跟随红色色块",
        "track": "以赛道中线纠偏，丢线即停",
        "voice": "前进  /  左转  /  右转  /  停止",
    }[key]
    a.text(22, 378, note, 15, MUTED)
    if key == "track":
        a.box((16,42,352,345), 16, PAPER)
        a.text(22,46,"循迹监视器",25,INK,"bold")
        a.box((60,79,308,267),10,DARK)
        a.text(184,173,"启动后显示赛道画面",16,WHITE,"zh","mm")
        a.text(37,282,"等待启动",20,INK,"bold")
        for i,(tag,col) in enumerate((("左边","#1A8155"),("右边","#AF4931"),("中线","#907000"),("估算","#007B88"))):
            x=22+83*i
            a.box((x,414,x+76,444),8,WHITE,EDGE)
            a.oval((x+8,425,x+16,433),col)
            a.text(x+22,421,tag,13,INK)
    footer(a, "开始收音" if key == "voice" else "启动模式", "返回首页")
    a.save(ASSETS / (key + ".png"))


def device():
    a = Art()
    top(a)
    a.text(20, 58, "设备与自检", 32, INK, "bold")
    for y, label in [(146, "Wi-Fi 地址"), (249, "策略与 IMU")]:
        a.box((20, y, 348, y + 93), 15, WHITE, EDGE)
        a.text(39, y + 16, label, 15, MUTED)
    a.box((20, 363, 348, 428), 15, SOFT)
    a.text(40, 387, "系统设置", 17, INK)
    chevron(a, 319, 396)
    footer(a, "运行自检", "返回首页")
    a.save(ASSETS / "device.png")


def generate():
    ASSETS.mkdir(exist_ok=True)
    a = Art()
    top(a)
    a.text(22,72,"退出 Micro Duck？",30,INK,"bold")
    a.text(23,140,"退出后将回到系统桌面。",18,MUTED)
    footer(a,"继续使用","确认退出")
    a.save(ASSETS / "confirm.png")
    home()
    device()
    for key, title in MODES:
        detail(key, title)
    stop = Art(202, 46)
    stop.box((0, 0, 201, 45), 14, "#784654")
    stop.text(101, 22, "停止模式", 16, WHITE, "bold", "mm")
    stop.save(ASSETS / "stop_button.png")
    states = {
        "listening": "正在听…",
        "model": "缺少语音模型",
        "device": "麦克风不可用",
        "quiet": "未听清，请重试",
        "forward": "前进",
        "left": "左转",
        "right": "右转",
        "stop": "停止",
    }
    for key, title in states.items():
        a = Art(303, 47, WHITE)
        a.text(4, 7, title, 23, VIOLET, "bold")
        a.save(ASSETS / f"status_{key}.png")
    icon = Art(160, 160, DARK)
    mascot(icon, -2, 9, 1.08)
    icon.save(ROOT / "icon.png", (128, 128))
    for k in range(8):
        a = Art(bg=DARK)
        t = k / 7
        dy = round(16 * (1 - t) ** 2)
        mascot(a, 68, 104 + dy, 1.50)
        a.text(184, 363, "Micro Duck", 39, WHITE, "italic", "mt")
        for j in range(4):
            a.box(
                (153 + j * 16, 442, 163 + j * 16, 445),
                1.5,
                APRICOT if j <= int(t * 3) else HAZE,
            )
        a.save(ASSETS / f"splash{k}.png")


if __name__ == "__main__":
    generate()

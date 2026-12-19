"""Portable viewing copy. Excludes service scripts, paired sessions and weights."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import math
import json

HERE=Path(__file__).resolve().parent
APP=HERE.parent
BUNDLE=APP/"MicroDuck-离线演示.zip"

def items():
    files={
        "01-双形态巡检.mp4":APP/"双形态巡检.mp4",
        "02-巡检地图与合成走廊.html":APP/"离线地图.html",
        "03-FT步行复盘.html":HERE/"tour/ft-ui/walk-review.html",
        "04-FT轮滑复盘.html":HERE/"tour/ft-ui/roll-review.html",
        "05-手机控制台.png":HERE/"phone.png",
        "06-电脑控制台.png":HERE/"desktop.png"
    }
    results=[]
    for form,title in [("walk","步行"),("roll","轮滑")]:
        run=json.loads((HERE/"tour/ft-ui"/(form+"-browser.json")).read_text("utf8"))
        end=run["end"]
        assert run["pass"] and not run["errors"] and end["engine"]=="ft"
        results.append(f'{title}   {end["time"]:.2f} 秒   距起点 {math.hypot(*end["position"][:2])*100:.1f} 厘米   {end["points"]:,} 个点')
    guide="""MicroDuck   双形态自主巡检
解压后观看，全部文件可离线使用。

01  两种形态并排展示。白色赛道巡线一圈，识别并靠近红标，云台复查，再按深度地图规划返航。视频采用默认装配、6 V 参数和 4 倍速，来自独立的仿真运行。

02  直接用浏览器打开。点浅色区域，绿色线显示 BFS 格心路线，黄色线显示实际仿真轨迹。点击三维点云可拖动旋转。第三组为合成走廊深度回放，存在纵向定位退化。

03 和 04  飞特背架的等质量对照。只更新主板、扩展板和风扇三个实体包络及对应惯量，质量仍为估计值。两次运行均通过手机尺寸浏览器上传合成口令，以下为仿真时间。
"""+"\n".join(results)+"""

05 和 06  手机与电脑界面截图。操作控制台请在项目电脑的 15_双形态具身控制 目录双击启动控制台.cmd 或手机联调.cmd。

本包用于展示仿真记录，离线查看器不控制舵机。传感器、无线环境和机器人均未在实物上完成验收。仿真停车不能代表真实制动。
"""
    return {"00-先看这里.txt":guide.replace("\n","\r\n").encode("utf-8-sig"),
            **{name:path.read_bytes() for name,path in files.items()}}

def check():
    files=items()
    with ZipFile(BUNDLE) as z:
        assert z.testzip() is None and z.namelist()==list(files)
        for name,data in files.items():
            assert data==z.read(name)
            if name.endswith(".html"):
                assert not any(word in data for word in (b"X-Duck-Key",b"/api/command",b"127.0.0.1",b"C:\\Users"))
    return dict(files=len(files),bytes=BUNDLE.stat().st_size,sha256=hashlib.sha256(BUNDLE.read_bytes()).hexdigest())

if __name__=="__main__":
    with ZipFile(BUNDLE,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name,raw in items().items():
            z.writestr(name,raw)
    print(json.dumps(check()))

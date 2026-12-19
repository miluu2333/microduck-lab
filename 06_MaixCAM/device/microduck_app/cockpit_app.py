from pathlib import Path
import json
import subprocess
import sys
import time
from live_modes import LiveModes
from lap_track import Lap

ROOT = Path(__file__).resolve().parent
W, H = 368, 552
MODES = ("remote", "vla", "vision", "voice", "track")


def hotspot(page, x, y):
    if page.startswith("splash"):
        return "home"
    if page == "home":
        for i, key in enumerate(MODES):
            left, top = 20 + (i % 2) * 170, 230 + (i // 2) * 83
            if (
                left <= x <= left + (328 if key == "track" else 158)
                and top <= y <= top + 73
            ):
                return key
    if 493 <= y <= 537:
        if 232 <= x <= 348:
            return "confirm" if page == "home" else ("exit" if page == "confirm" else "home")
        if 20 <= x <= 222:
            return {"confirm": "home", "home": "device", "device": "check", "voice": "listen"}.get(
                page, "toggle"
            )
    if page == "device" and 20 <= x <= 348 and 363 <= y <= 428:
        return "settings"


def portrait_xy(x, y, w, h):
    # Landscape frame is displayed rotated 90 degrees clockwise.
    pw, ph = (h, w) if w > h else (w, h)
    if w > h:
        x, y = y, w - 1 - x
    scale = min(pw / W, ph / H)
    rw, rh = int(W * scale), int(H * scale)
    return (int((x - (pw - rw) // 2) * W / rw), int((y - (ph - rh) // 2) * H / rh))


def wifi_status():
    for device in sorted(Path("/sys/class/net").glob("wl*")):
        try:
            addresses = subprocess.check_output(
                ["ip", "-o", "-4", "addr", "show", "dev", device.name],
                text=True,
                timeout=0.5,
            ).split()
        except (OSError, subprocess.SubprocessError):
            continue
        if "inet" in addresses:
            return addresses[addresses.index("inet") + 1].split("/")[0]
    return ""


def main():
    from maix import app, display, image, touchscreen

    disp = display.Display()
    touch = None
    check = None
    listener = None
    listen_deadline = 0
    bank = {}
    runtime = LiveModes()
    ports = runtime.ports
    now = time.monotonic

    lap = Lap()
    preview_failed = False

    def asset(key):
        # Keep only one splash bitmap in RAM while the launch sequence plays.
        if key not in bank:
            for cached in tuple(bank):
                if cached.startswith("splash") or (key in (*MODES, "device", "home", "confirm") and cached in (*MODES, "device", "home", "confirm")):
                    del bank[cached]
        if key not in bank:
            bank[key] = image.load(str(ROOT / "cockpit" / (key + ".png")))
        return bank[key]

    panel = image.Image(disp.width(), disp.height())

    def show(frame):
        w, h = disp.width(), disp.height()
        pw, ph = (h, w) if w > h else (w, h)
        scale = min(pw / W, ph / H)
        rw, rh = int(W * scale), int(H * scale)
        if (rw, rh) != (W, H):
            frame = frame.resize(rw, rh)
        if w > h:
            frame = frame.rotate(270)
        panel.draw_image((w - frame.width()) // 2, (h - frame.height()) // 2, frame)
        disp.show(panel)

    try:
        touch = touchscreen.TouchScreen()
        page = "splash0"
        start = now()
        screen_start = start
        frame = image.Image(W, H)
        previous = None
        pressed = False
        active = None
        ripple = None
        dirty = True
        oldpage = None
        result = ""
        address = ""
        next_ip = 0
        seq = 0
        session = runtime.select(None)
        enabled = False
        next_readout = 0
        state_line = ""
        check_result = ""
        deadline = 0
        while not app.need_exit():
            t = now()
            if lap.active:
                try: lap.poll()
                except OSError: lap.msg = "ODOM READ ERROR"
            x, y, down = touch.read()
            x, y = portrait_xy(x, y, disp.width(), disp.height())
            action = None
            if page.startswith("splash"):
                idx = int((t - start) / 0.075)
                if idx >= 8:
                    action = "home"
                elif page != f"splash{idx}":
                    page = f"splash{idx}"
                    dirty = True
            target = hotspot(page, x, y)
            if down and not pressed:
                active = target
                ripple = (x, y, t) if target else None
                dirty = True
            if not down and pressed:
                if active and previous == active:
                    action = active
                active = None
            if down:
                previous = target
            pressed = down
            if action == "exit":
                app.set_exit_flag(True)
                break
            if action == "settings":
                app.switch_app("settings")
                break
            if action in ("home", "confirm", "device", *MODES):
                if listener is not None:
                    listener.kill()
                    listener.communicate()
                    listener = None
                if lap.active:
                    try: lap.end("interrupted")
                    except OSError: lap.msg = "SAVE ERROR"
                oldpage, page = None, action
                preview_failed = False
                screen_start = t
                dirty = True
                result = ""
                ripple = None
                active = None
                enabled = False
                state_line = ""
                session = runtime.select(page if page == "voice" else None)
                seq = 0
            elif action == "listen" and listener is None:
                try:
                    listener = subprocess.Popen(
                        [sys.executable, str(ROOT / "voice_kws.py")],
                        stdout=subprocess.PIPE,
                    )
                    listen_deadline = t + 9
                    result = "listening"
                except OSError:
                    result = "device"
                dirty = True
            elif action == "toggle" and page in MODES:
                enabled = not enabled
                session = runtime.select(page if enabled else None)
                result = "CONNECT INPUT" if enabled else "STOPPED"
                if page == "track":
                    try:
                        if enabled: lap.start()
                        else: lap.end("manual-stop")
                    except OSError: lap.msg = "LOG ERROR"
                    if not enabled: result = lap.msg
                dirty = True
            if enabled and t >= next_readout:
                snapshot = runtime.state()
                result = snapshot["status"] or "WAITING"
                readout = f"V {snapshot['vx']:+.2f}    W {snapshot['wz']:+.2f}"
                if page == "vision":
                    readout = f"YAW {snapshot['head_yaw']:+.2f}   PITCH {snapshot['head_pitch']:+.2f}"
                dirty |= readout != state_line
                state_line = readout
                dirty = True
                next_readout = t + 0.17
            elif action == "check" and check is None:
                try:
                    check = subprocess.Popen(
                        [sys.executable, "-u", str(ROOT / "main.py"), "--self-test"]
                    )
                    deadline = t + 25
                    check_result = "RUNNING"
                except OSError:
                    check_result = "START FAILED"
                dirty = True
            if listener is not None and (
                listener.poll() is not None or t >= listen_deadline
            ):
                if listener.poll() is None:
                    listener.kill()
                data, _ = listener.communicate()
                listener = None
                try:
                    event = json.loads(data)
                    result = event["status"]
                    if result == "ok":
                        seq += 1
                        accepted = ports.voice(
                            session, seq, event["stamp"], event["word"]
                        )
                        result = (
                            {
                                "前进": "forward",
                                "左转": "left",
                                "右转": "right",
                                "停止": "stop",
                            }[event["word"]]
                            if accepted
                            else "quiet"
                        )
                except (KeyError, TypeError, ValueError):
                    result = "quiet" if t >= listen_deadline else "device"
                dirty = True
            if check is not None and (check.poll() is not None or t > deadline):
                if check.poll() is None:
                    check.kill()
                    check.wait()
                    check_result = "TIMEOUT"
                else:
                    check_result = "PASS" if check.returncode == 0 else "FAILED"
                check = None
                dirty = True
            if page in ("device", "remote", "vla") and t >= next_ip:
                ip = wifi_status() or "OFFLINE"
                dirty |= ip != address
                address = ip
                next_ip = t + 2
            if ripple or oldpage:
                dirty = True
            if dirty:
                frame.draw_image(0, 0, asset(page))
                ink = image.Color.from_rgb(84, 71, 145)
                if page == "voice" and result:
                    frame.draw_image(33, 275, asset("status_" + result))
                elif page in MODES and result:
                    frame.draw_rect(
                        33, 275, 302, 47, image.Color.from_rgb(255, 254, 250), -1
                    )
                    frame.draw_string(37, 280, result, ink, 1.1)
                    if enabled:
                        frame.draw_string(37, 310, state_line, ink, 0.9)
                if page == "track" and not enabled and lap.map:
                    frame.draw_rect(64,83,240,180,image.Color.from_rgb(246,246,240),-1)
                    for i,(u,v,br) in enumerate(lap.map):
                        if i and not br:
                            a,b,_=lap.map[i-1];frame.draw_line(64+a,83+b,64+u,83+v,ink,1)
                    for (u,v,_),color in [(lap.map[0],(0,160,50)),(lap.map[-1],(230,70,25))]:
                        frame.draw_circle(64+u,83+v,3,image.Color.from_rgb(*color),1)
                if page == "track" and enabled:
                    frame.draw_string(22,455,lap.msg,ink,1.0)
                    view = runtime.track_preview()
                    if view and not preview_failed:
                        try:
                            _, rgb, sw, sh, edges = view
                            preview = image.from_bytes(sw, sh, image.Format.FMT_RGB888, rgb)
                            left = image.Color.from_rgb(30, 240, 85)
                            right = image.Color.from_rgb(255, 75, 35)
                            preview = preview.resize(240, 180)
                            yellow = image.Color.from_rgb(255, 230, 0)
                            cyan = image.Color.from_rgb(0, 235, 255)
                            for row, lx, rx, mid in edges:
                                y = round(row * 179 / (sh-1))
                                for x, color in ((lx,left), (rx,right), (mid,cyan if lx is None or rx is None else yellow)):
                                    if x is not None and 0 <= x < sw:
                                        u = round(x * 239 / (sw-1))
                                        preview.draw_line(u, max(0,y-1), u, min(179,y+2), color, 2)
                            frame.draw_image(64, 83, preview)
                        except Exception as error:
                            preview_failed = True
                            print("Micro Duck track preview:", error, flush=True)
                    if preview_failed:
                        frame.draw_string(64, 150, "PREVIEW ERROR", ink, 1.1)
                if enabled:
                    frame.draw_image(20, 493, asset("stop_button"))
                if page in ("remote", "vla") and enabled:
                    if address and address != "OFFLINE":
                        frame.draw_string(22, 409, f"http://{address}:8765", ink, 0.95)
                    else:
                        frame.draw_string(22, 409, "CONNECT WI-FI IN SETTINGS", ink, 0.8)
                    code = runtime.pairing_code
                    frame.draw_string(22, 443, f"CODE  {code}" if code else "USE CONFIGURED TOKEN", ink, 0.9)
                if page == "device":
                    frame.draw_string(39, 210, address, ink, 1.4)
                    frame.draw_string(39, 313, check_result or "READY", ink, 1.4)
                if ripple:
                    px, py, born = ripple
                    p = (t - born) / 0.24
                    if p < 1:
                        frame.draw_circle(px, py, 3 + int(13 * p), ink, 1)
                    else:
                        ripple = None
                if oldpage:
                    fraction = min(1, (t - screen_start) / 0.20)
                    if fraction < 1:
                        frame.draw_image(
                            -int(W * (1 - (1 - fraction) ** 3)), 0, asset(oldpage)
                        )
                    else:
                        oldpage = None
                show(frame)
                dirty = False
            time.sleep(0.03)
    finally:
        try: lap.end("interrupted")
        except OSError: pass
        runtime.close()
        if listener is not None:
            listener.kill()
            listener.communicate()
        if check is not None and check.poll() is None:
            check.kill()
            check.wait()
        if touch is not None:
            touch.close()
        disp.close()

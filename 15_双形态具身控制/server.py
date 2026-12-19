"""MicroDuck simulation HTTP UI. No actuator/board transport."""
from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import secrets
import socket
import threading
from urllib.parse import urlsplit
import webbrowser

from duck_env import HERE
from speech_candidates import decode_for_ui
from hub import Hub, encode
import cv2

WEB = HERE / "web"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/control.js": ("control.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8"),
          "/duck.svg": ("duck.svg", "image/svg+xml")}
PRIVATE = tuple(map(ipaddress.ip_network, ("192.0.2.10/8", "192.0.2.10/12","192.0.2.10/16")))


def private(ip):
    return any(ipaddress.ip_address(ip) in net for net in PRIVATE)


def lan_address(preferred=None):
    if preferred:
        if not private(preferred):
            raise ValueError("请选择本机局域网 IPv4 地址")
        return preferred
    ips = {addr[4][0] for addr in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    ips = sorted((x for x in ips if private(x)), key=lambda x: (not x.startswith("192.168."), x))
    if not ips:
        raise RuntimeError("没有可用的局域网地址，请连接可信 Wi-Fi 后重试")
    return ips[0]


def qrcode(url):
    data = cv2.QRCodeEncoder_create().encode(url)
    data = cv2.copyMakeBorder(data, 4,4,4,4, cv2.BORDER_CONSTANT, value=255)
    bitmap = cv2.resize(data, None, fx=9, fy=9, interpolation=cv2.INTER_NEAREST)
    return cv2.imencode(".png", bitmap)[1].tobytes()


class Api(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True
    protocol_version = "HTTP/1.1"
    server_version = "DuckSim"
    sys_version = ""
    timeout = 12

    def log_message(self, *args):
        return

    def send(self, body, mime="application/json; charset=utf-8", code=200):
        if not isinstance(body, bytes):
            body = encode(body)
        try:
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; object-src 'none'; frame-ancestors 'none'; "
                             "img-src 'self' blob:; style-src 'self' 'unsafe-inline'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def error(self, reason, code=400):
        self.close_connection = True
        self.send({"error": reason}, code=code)

    def auth(self):
        key = self.headers.get("X-Duck-Key", "")
        if not key.isascii() or not hmac.compare_digest(key, self.server.key):
            self.error("请在电脑重新扫码配对", 403)
            return False
        return True

    def same_host(self):
        host = self.headers.get("Host", "")
        if host not in self.server.hosts or self.headers.get("Origin", "http://" + host) != "http://" + host:
            self.error("请使用启动页给出的地址", 403)
            return False
        return True

    def do_GET(self):
        if not self.same_host():
            return
        path = urlsplit(self.path).path
        local = self.client_address[0] == "127.0.0.1" and self.server.server_address[0] == "127.0.0.1"
        if path in STATIC:
            name, mime = STATIC[path]
            self.send((WEB/name).read_bytes(), mime)
            return
        if path == "/api/local" and local:
            self.send(dict(key=self.server.key, phone=self.server.lan))
            return
        if not self.auth():
            return
        hub = self.server.hub
        if not hub.thread.is_alive():
            self.error("仿真进程已停止", 503)
        elif path == "/api/state":
            self.send(hub.state)
        elif path in ("/api/cloud.ply", "/api/preview.ply"):
            self.send(hub.cloud.ply(path.endswith("preview.ply")), "application/octet-stream")
        elif path == "/api/review.html":
            from mapping_lab.viewer.build import capture
            try:
                record,ply=hub.export_map()
                self.send(capture(record,ply).encode("utf8"),"application/octet-stream")
            except ValueError as exc:
                self.error(str(exc),409)
        elif path == "/api/map":
            self.send(hub.grid)
        elif path in ("/rgb.jpg", "/body.jpg", "/depth.jpg"):
            jpeg = hub.photos.get(path[1:-4])
            if jpeg is None:
                self.error("当前无此视图", 404)
            else:
                self.send(jpeg, "image/jpeg")
        elif path == "/api/qr.png" and local and self.server.lan:
            self.send(qrcode(self.server.lan + "/#" + self.server.key), "image/png")
        else:
            self.error("未找到", 404)

    def do_POST(self):
        if not (self.same_host() and self.auth()):
            return
        path = urlsplit(self.path).path
        if path == "/api/exit" and self.client_address[0] == "127.0.0.1" and self.server.server_address[0] == "127.0.0.1":
            self.close_connection = True
            self.send({"ending": True})
            self.server.hub.quit.set()
            self.server.hub.wake.set()
            return
        if path not in ("/api/command", "/api/speech"):
            return self.error("未找到", 404)
        try:
            size = int(self.headers.get("Content-Length", "-1"))
            if not 0 < size <= (2500000 if path == "/api/speech" else 4096):
                return self.error("输入长度不符", 413)
            data = self.rfile.read(size)
            if len(data) != size:
                return self.error("数据传输未完成")
            if path == "/api/speech":
                try:
                    hub=self.server.hub
                    self.send(decode_for_ui(hub.recognizer,data,paused=json.loads(hub.state).get("paused") is True))
                except ValueError as e:
                    self.error(str(e)[:100])
                except Exception:
                    self.error("请重录一段清晰的短语音")
                return
            msg = json.loads(data)
            if not isinstance(msg, dict):
                raise ValueError("指令格式错误")
            self.send(self.server.hub.request(msg))
        except (ValueError, TypeError, OverflowError, RecursionError) as e:
            self.error(str(e)[:150], 409)


class UiServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False
    request_queue_size = 24

    def __init__(self, hub, ip, port, key, lan=None):
        self.hub, self.key, self.lan = hub, key, lan
        super().__init__((ip, port), Api)
        port = self.server_address[1]
        self.hosts = {f"{ip}:{port}"}
        if ip == "127.0.0.1":
            self.hosts.add(f"localhost:{port}")


def main():
    ap = argparse.ArgumentParser(description="MicroDuck 双形态桌面仿真，不连接实物")
    ap.add_argument("--port", type=int, default=8866)
    ap.add_argument("--engine", choices=("quick", "physics", "ft"), default="physics")
    ap.add_argument("--form", choices=("walk", "roll"), default="walk")
    ap.add_argument("--phone", action="store_true", help="仅在可信局域网启用手机扫码")
    ap.add_argument("--ip", help="指定 PC 的局域网 IPv4，多网卡时使用")
    ap.add_argument("--open", action="store_true", help="打开本机控制台")
    args = ap.parse_args()
    if not 1024 <= args.port <= 65535:
        ap.error("端口号须在 1024–65535 范围内")
    hub = Hub(args.engine, args.form)
    key = secrets.token_urlsafe(24)
    lan = lan_address(args.ip) if args.phone else None
    url = f"http://127.0.0.1:{args.port}"
    servers = []
    try:
        servers.append(UiServer(hub, "127.0.0.1", args.port, key, f"http://{lan}:{args.port}" if lan else None))
        if lan:
            servers.append(UiServer(hub, lan, args.port, key))
        hub.start()
        for srv in servers:
            threading.Thread(target=srv.serve_forever,daemon=True).start()
        print("MicroDuck 桌面仿真   " + url, flush=True)
        print("电脑端点击「手机连接」扫码。" if lan else "仅限本机，手机使用请启动手机联调版。", flush=True)
        print("关闭此窗口或按 Ctrl+C 结束。没有硬件输出。", flush=True)
        if args.open:
            webbrowser.open(url)
        while hub.thread.is_alive():
            hub.thread.join(1.)
    except KeyboardInterrupt:
        pass
    finally:
        for srv in servers:
            srv.server_close()
        if hub.thread.is_alive():
            hub.close()


if __name__ == "__main__":
    main()


"""Authenticated LAN input and latest-frame exchange for the five-mode app."""

import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import time
from threading import Thread


class Lan:
    def __init__(self, runtime, token, address):
        page = Path(__file__).with_name("remote.html").read_bytes()
        self.server = ThreadingHTTPServer(address, Request)
        self.server.remote_page = page
        self.server.runtime = runtime
        self.server.token = token.encode("utf8")
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


class Request(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(1.5)
        super().setup()

    def log_message(self, *args):
        pass

    def reply(self, status, value, kind="application/json", headers=None):
        payload = json.dumps(value).encode() if kind == "application/json" else value
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        for key, val in (headers or {}).items():
            self.send_header(key, str(val))
        self.end_headers()
        self.wfile.write(payload)

    def authorized(self):
        value = self.headers.get("Authorization", "").encode("utf8")
        if hmac.compare_digest(value, b"Bearer " + self.server.token):
            return True
        self.reply(401, {"ok": False})
        return False

    def do_GET(self):
        if self.path in ("/", "/remote", "/remote/"):
            self.reply(200, self.server.remote_page, "text/html; charset=utf-8")
            return
        if not self.authorized():
            return
        if self.path == "/state":
            self.reply(200, self.server.runtime.state())
        elif self.path == "/frame.jpg":
            frame = self.server.runtime.frame()
            if frame is None:
                self.reply(503, {"error": "no fresh frame"})
            else:
                session, seq, _, jpeg = frame
                self.reply(
                    200,
                    jpeg,
                    "image/jpeg",
                    {"X-Duck-Session": session, "X-Duck-Frame": seq},
                )
        else:
            self.reply(404, {"ok": False})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path not in ("/remote", "/intent", "/remote/stop"):
            self.reply(404, {"ok": False})
            return
        received = time.monotonic()
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2048:
                raise ValueError("invalid content length")
            obj = json.loads(self.rfile.read(size))
            if not isinstance(obj, dict):
                raise ValueError("expected an object")
            ok = self.server.runtime.submit(self.path, obj, received)
        except (ValueError, KeyError, TypeError, OverflowError, TimeoutError):
            self.reply(400, {"ok": False})
            return
        self.reply(
            200 if ok else 409,
            {
                "ok": ok,
                "board_time": time.monotonic(),
                "command_link": self.server.runtime.command_link,
            },
        )

"""假的 OpenAI 兼容 VLM 服务端（纯标准库），用来把 HTTP 这一层也测到。

为什么需要：`tools/run_nav.py` 里的 VLM 档用的是策略级 mock（直接调规则策略），
HTTP 客户端、请求体、base64 图片、鉴权头、超时、解析容错这些**一行都没被执行过**。
真正的模型端点没到手之前，用这个服务端把客户端代码跑通，比"等端点来了再说"强。

用法
----
    .venv\\Scripts\\python tools\\mock_vlm_server.py --port 9d00
    # 然后
    $env:VLM_BASE_URL="http://127.0.0.1:9d00/v1"
    .venv\\Scripts\\python tools\\run_nav.py --frames 60 --serve-vlm

模式（--mode）
--------------
* ok      正常返回一个 JSON（默认）
* garbage 返回一段没有 JSON 的废话（考解析兜底）
* slow    故意慢 --delay 秒（考超时兜底）
* error   返回 500（考异常兜底）
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CONFIG = {"mode": "ok", "delay": 0.0, "hits": 0}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):    # 安静
        pass

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n)
        CONFIG["hits"] += 1
        try:
            req = json.loads(raw)
        except json.JSONDecodeError:
            req = {}

        # 基本契约检查：必须带图片和 system 提示，否则算"客户端发错"
        content = req.get("messages", [{}])[-1].get("content")
        has_image = isinstance(content, list) and any(
            isinstance(c, dict) and c.get("type") == "image_url" for c in content)
        has_system = any(m.get("role") == "system" for m in req.get("messages", []))

        mode = CONFIG["mode"]
        if mode == "slow":
            time.sleep(CONFIG["delay"])
        if mode == "error":
            self._send(500, {"error": "boom"})
            return
        if mode == "garbage":
            text = "我看不清，可能往左，也可能往右，总之别撞。"
        else:
            text = json.dumps({"vx": 0.22, "vy": 0.0, "yaw": -0.15,
                               "reason": f"但右侧目标 (img={has_image}, sys={has_system})"},
                              ensure_ascii=False)
        self._send(200, {"choices": [{"message": {"role": "assistant", "content": text}}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    def do_GET(self):
        self._send(200, {"hits": CONFIG["hits"], "mode": CONFIG["mode"]})


def serve(port: int = 9100, mode: str = "ok", delay: float = 0.0) -> ThreadingHTTPServer:
    CONFIG["mode"], CONFIG["delay"] = mode, delay
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    return srv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9100)
    ap.add_argument("--mode", default="ok", choices=["ok", "garbage", "slow", "error"])
    ap.add_argument("--delay", type=float, default=3.0)
    args = ap.parse_args()
    srv = serve(args.port, args.mode, args.delay)
    print(f"mock VLM on http://127.0.0.1:{args.port}/v1  mode={args.mode}")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

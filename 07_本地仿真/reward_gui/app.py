#!/usr/bin/env python3
"""奖励调参 GUI —— 浏览器里的滑块 + 一键训练 + 实时曲线。

为什么不用 Isaac Sim：那是"场景/物理编辑"的 GUI，奖励仍然写在 YAML/Python 里；
要 20 GB+ 和 RTX 显卡，Isaac Lab 还只官方支持 Linux。这个脚本用标准库实现，
几秒钟起来，改的是 UniLab 的 reward 权重，跑的是本机 CPU 训练。

启动：
    D:/资料/MicroDuck/07_本地仿真/.venv_unilab/Scripts/python.exe app.py
然后浏览器打开 http://127.0.0.1:8770
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
UNILAB = os.path.abspath(os.path.join(HERE, "..", "..", "10_社区成果", "improvements", "unilab"))
CONF = os.path.join(UNILAB, "src", "unilab", "conf", "ppo", "task")
TRAIN_EXE = os.path.join(os.path.dirname(sys.executable), "train.exe")
PORT = 8770

STATE = {
    "proc": None,
    "log": [],
    "curves": [],          # [(iteration, mean_reward)]
    "overrides": [],
}


# ---------------- 配置读取 ----------------
def list_tasks():
    out = []
    if not os.path.isdir(CONF):
        return out
    for name in sorted(os.listdir(CONF)):
        if os.path.exists(os.path.join(CONF, name, "base.yaml")):
            out.append(name)
    return out


def load_schema(task: str):
    """把 reward 段里的数值项拍平成滑块列表。"""
    path = os.path.join(CONF, task, "base.yaml")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    reward = cfg.get("reward") or {}
    groups = []
    for term, body in reward.items():
        if not isinstance(body, dict):
            continue
        items = []
        w = body.get("weight")
        if isinstance(w, (int, float)):
            items.append({
                "path": f"reward.{term}.weight", "label": "权重",
                "value": float(w), "min": -200.0, "max": 200.0, "step": 0.1,
            })
        params = body.get("params") or {}
        if isinstance(params, dict):
            for k, v in params.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    items.append({
                        "path": f"reward.{term}.params.{k}", "label": k,
                        "value": float(v),
                        "min": min(0.0, float(v) * 3), "max": max(1.0, abs(float(v)) * 3 or 1.0),
                        "step": 0.01 if abs(float(v)) < 1 else 0.1,
                    })
        groups.append({"term": term, "func": body.get("func", ""), "items": items})
    return {"task": task, "reward_groups": groups}


# ---------------- 训练进程 ----------------
def _reader(proc, q):
    for raw in proc.stdout:
        line = raw.rstrip("\n")
        q.put(line)
    q.put(None)


def start_run(task: str, overrides: list[str], iterations: int, envs: int):
    if STATE["proc"] and STATE["proc"].poll() is None:
        return {"ok": False, "error": "已有训练在跑"}

    cmd = [TRAIN_EXE, "--algo", "ppo", "--task", task, "--sim", "mujoco",
           f"algo.max_iterations={iterations}", f"algo.num_envs={envs}",
           "~algo.resume", *overrides]
    env = dict(os.environ, HF_ENDPOINT="https://hf-mirror.com", PYTHONUNBUFFERED="1")

    STATE["log"].clear()
    STATE["curves"].clear()
    STATE["overrides"] = overrides
    STATE["log"].append("$ " + " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=UNILAB, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="ignore", env=env)
    STATE["proc"] = proc
    q: queue.Queue = queue.Queue()
    threading.Thread(target=_reader, args=(proc, q), daemon=True).start()

    def pump():
        while True:
            line = q.get()
            if line is None:
                STATE["log"].append("--- 进程结束 ---")
                return
            STATE["log"].append(line)
            if "Mean reward:" in line:
                try:
                    val = float(line.split("Mean reward:")[1].strip())
                    it = sum(1 for c in STATE["curves"]) 
                    STATE["curves"].append([it, val])
                except ValueError:
                    pass

    threading.Thread(target=pump, daemon=True).start()
    return {"ok": True, "pid": proc.pid}


# ---------------- HTTP ----------------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/":
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if u.path == "/api/tasks":
            return self._send(200, json.dumps(list_tasks()))
        if u.path == "/api/schema":
            task = urllib.parse.parse_qs(u.query).get("task", ["go2_joystick_flat"])[0]
            try:
                return self._send(200, json.dumps(load_schema(task), ensure_ascii=False))
            except Exception as e:
                return self._send(500, json.dumps({"error": str(e)}))
        if u.path == "/api/state":
            proc = STATE["proc"]
            return self._send(200, json.dumps({
                "running": bool(proc and proc.poll() is None),
                "log": STATE["log"][-400:],
                "curves": STATE["curves"],
                "overrides": STATE["overrides"],
            }, ensure_ascii=False))
        return self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/api/run":
            r = start_run(body.get("task", "go2_joystick_flat"),
                          body.get("overrides", []),
                          int(body.get("iterations", 20)),
                          int(body.get("envs", 16)))
            return self._send(200, json.dumps(r, ensure_ascii=False))
        if self.path == "/api/stop":
            p = STATE["proc"]
            if p and p.poll() is None:
                p.terminate()
                return self._send(200, json.dumps({"ok": True}))
            return self._send(200, json.dumps({"ok": False, "error": "没有在跑的进程"}))
        return self._send(404, json.dumps({"error": "not found"}))


def main():
    if not os.path.exists(TRAIN_EXE):
        print(f"找不到 {TRAIN_EXE}\n先用 07_本地仿真/UniLab验证.md 里的步骤装好环境。")
        return 1
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"奖励调参 GUI 已启动： http://127.0.0.1:{PORT}")
    print(f"任务目录：{CONF}")
    print("按 Ctrl+C 退出")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

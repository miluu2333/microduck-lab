"""Service adapter. A single simulation owner keeps OpenGL and MuJoCo on one thread."""
from dataclasses import dataclass, field
import itertools
import json
from queue import PriorityQueue, Empty, Full
import threading
import time
import traceback

from pilot import Pilot, DT
import arena
from cloud import Cloud


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf8")


@dataclass
class Call:
    body: dict
    reply: threading.Event = field(default_factory=threading.Event)
    expiry: float = field(default_factory=lambda: time.monotonic() + .7)
    error: str = ""
    state: bytes = b""


class Hub:
    def __init__(self, engine, form):
        self.args = engine, form
        self.inbox = PriorityQueue(128)
        self.counter = itertools.count()
        self.ready = threading.Event()
        self.quit = threading.Event()
        self.wake = threading.Event()
        self.state = self.grid = b"{}"
        self.photos = {}
        self.cloud = Cloud()
        self.snapshot_lock = threading.Lock()
        self.map_source = None
        self.problem = ""
        self.thread = threading.Thread(target=self._run, name="simulation", daemon=True)

    def start(self):
        self.thread.start()
        if not self.ready.wait(30.) or self.problem:
            raise RuntimeError(self.problem or "初始化超时")

    def close(self):
        self.quit.set()
        self.wake.set()
        self.thread.join(5.)

    def request(self, body):
        if not self.thread.is_alive():
            raise ValueError("仿真未运行")
        item = Call(body)
        try:
            self.inbox.put_nowait((0 if body.get("op") == "stop" else 1, next(self.counter), item))
        except Full:
            raise ValueError("请求过多")
        self.wake.set()
        if not item.reply.wait(6):
            raise ValueError("仿真没有及时响应")
        if item.error:
            raise ValueError(item.error)
        return item.state

    def export_map(self):
        """A coherent paused snapshot of the latest observation, without the control session."""
        with self.snapshot_lock:
            state = json.loads(self.state)
            if not state.get("paused"):
                raise ValueError("请先停车再导出离线复盘")
            grid = json.loads(self.grid)
            record = dict(format="MicroDuck-ToF-1", units="metres, radians", source="simulation",
                          time_s=state["pose"]["t"], form=state["form"], engine=state["engine"],
                          legend=["unknown","free","occupied","inflated"], trace=state["trace"], **grid)
            return record, self.cloud.ply(False)

    def _publish(self, p):
        with self.snapshot_lock:
            self._publish_locked(p)

    def _publish_locked(self, p):
        if self.last_frame != p.frame:
            if self.map_source is not p.mapper:
                self.cloud.clear()
                self.map_source = p.mapper
            self.cloud.add(p.depth, p.rgb, *p.sample_pose)
            self.photos["rgb"] = arena.jpg(p.rgb, 89)
            self.photos["depth"] = arena.jpg(arena.false_colour(p.depth), 92)
            self.grid = encode(p.map_data())
            self.last_frame = p.frame
            if p.engine != "quick" and (time.monotonic() >= self.render_at or p.paused):
                try:
                    self.photos["body"] = arena.jpg(p.robot.render(896,560), 88)
                    self.render_at = time.monotonic() + .112
                    self.render_error = ""
                except Exception as e:
                    self.render_error = "三维预览不可用 · " + type(e).__name__
                    self.render_at = time.monotonic() + 3.
                    self.photos.pop("body", None)
            elif p.engine == "quick":
                self.render_error = ""
                self.photos.pop("body", None)
        self.state = encode(dict(p.snapshot(), cloud_points=len(self.cloud.cells), render_error=self.render_error,
                                 body="body" in self.photos, sim_rate=round(self.rate,2)))

    def _run(self):
        p = None
        try:
            p = Pilot(*self.args)
            self.recognizer = p.recognizer
            self.render_error, self.render_at, self.last_frame, self.rate = "", 0., -1, 0.
            self._publish(p)
            self.ready.set()
            tick_at = publish_at = refresh = time.monotonic()
            n = 0
            while not self.quit.is_set():
                now = time.monotonic()
                try:
                    for _ in range(24):
                        try:
                            _, _, call = self.inbox.get_nowait()
                        except Empty:
                            break
                        try:
                            if now > call.expiry and call.body.get("op") != "stop":
                                raise ValueError("请求已过期")
                            p.command(call.body)
                            if call.body.get("op") == "reset":
                                tick_at = time.monotonic()
                            self._publish(p)
                            call.state = self.state
                        except ValueError as e:
                            call.error = str(e)
                        except Exception:
                            call.error = "无法切换，请检查本机模型和运行环境"
                            raise
                        finally:
                            call.reply.set()
                    now = time.monotonic()
                    if now >= tick_at:
                        if p.mode != "idle":
                            n += 1
                        p.tick(now)
                        tick_at += DT
                        if now - tick_at > .075:
                            tick_at = now + DT
                    if now >= publish_at:
                        self._publish(p)
                        publish_at = now + (.09 if p.paused else .04)
                    if now - refresh > 1:
                        self.rate = n * DT / (now - refresh)
                        n, refresh = 0, now
                except Exception as e:
                    traceback.print_exc()
                    p.fault = True
                    p.stop("仿真异常，已暂停 · " + type(e).__name__)
                    self._publish(p)
                self.wake.wait(max(0., tick_at - time.monotonic()))
                self.wake.clear()
        except Exception as e:
            traceback.print_exc()
            self.problem = str(e)
        finally:
            self.ready.set()
            if p is not None:
                p.close()


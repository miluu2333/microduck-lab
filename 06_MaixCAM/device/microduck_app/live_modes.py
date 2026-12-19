"""Live input sources and control readout. Does not operate a joint bus."""

from collections import deque
import json
import os
from pathlib import Path
import secrets
import socket
from threading import Event, Lock, Thread
import time
from cockpit_ports import Ports, REMOTE_TTL
from mode_lan import Lan
from track_vision import sample_rgb3, detect_track, native_red_detector, red_center


class LiveModes:
    def __init__(self):
        self.ports = Ports()
        self.mode = None
        self.session = self.ports.select(None)
        self.lock = Lock()
        self.latest = deque(maxlen=16)
        self.status = ""
        self.close_event = Event()
        self.lan = None
        self.remote_locked = False
        self.mobile_owner = None
        self.mobile_deadline = 0
        config = Path("/root/.microduck.json")
        self.config = {}
        try:
            if config.is_file():
                data = json.loads(config.read_text(encoding="utf8"))
                if not isinstance(data, dict):
                    raise ValueError("expected JSON object")
                self.config = data
        except (OSError, ValueError) as error:
            print("Micro Duck settings:", error, flush=True)
        self.token = os.environ.get(
            "MICRODUCK_LAN_TOKEN", str(self.config.get("lan_token", ""))
        )
        self.pairing_code = "" if self.token else secrets.token_hex(4)
        self.output_path = os.environ.get(
            "MICRODUCK_COMMAND_SOCKET", str(self.config.get("command_socket", ""))
        )
        self.socket = None
        self.command_link = "unconfigured"
        if self.output_path:
            self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            self.socket.setblocking(False)
            self.command_link = "unavailable"
        self.red_detector = red_center
        native = Path(__file__).resolve().with_name("libred_offset.so")
        if native.is_file():
            try:
                self.red_detector = native_red_detector(native)
            except (OSError, AttributeError) as error:
                print("Micro Duck native vision:", error, flush=True)
        self.track_view = None
        self.cam_worker = Thread(target=self._camera_loop, daemon=True)
        self.cam_worker.start()
        self.send_worker = Thread(target=self._output_loop, daemon=True)
        self.send_worker.start()

    def select(self, mode):
        with self.lock:
            if self.mode == "track" and mode != "track":
                print("Micro Duck: leaving track", flush=True)
            self.track_view = None
            self.mode = mode
            self.session = self.ports.select(mode)
            self.latest.clear()
            self.status = ""
            self.remote_locked = False
            self.mobile_owner = None
            self.mobile_deadline = 0
        token = self.token or self.pairing_code
        if mode in ("remote", "vla") and not self.lan:
            try:
                self.lan = Lan(self, token, ("0.0.0.0", 8765))
            except OSError:
                self.status = "LAN ERROR"
        return self.session

    def state(self):
        with self.lock:
            command = self.ports.sample_command()
            twist = command.twist
            status = self.status
            if self.mode == "remote" and status in ("PHONE", "GAMEPAD") and not self.ports.fresh():
                status = "READY"
            return {
                "mode": self.mode,
                "session": self.session,
                "status": status,
                "remote_locked": self.remote_locked,
                "command_link": self.command_link,
                "board_time": time.monotonic(),
                "last_seq": self.ports.sequence,
                "vx": twist.vx,
                "vy": twist.vy,
                "wz": twist.wz,
                "head_yaw": command.pose.head[2],
                "head_pitch": command.pose.head[1],
            }

    def track_preview(self):
        with self.lock:
            view = self.track_view
            if self.mode == "track" and view and time.monotonic() - view[0] < 0.8:
                return view

    def frame(self):
        with self.lock:
            if (
                self.mode == "vla"
                and self.latest
                and time.monotonic() - self.latest[-1][2] < 0.8
            ):
                return self.latest[-1]

    def submit(self, path, obj, stamp):
        def number(key):
            value = obj[key]
            if type(value) not in (int, float) or not -1e6 <= value <= 1e6:
                raise ValueError(key)
            return value

        with self.lock:
            if type(obj["session"]) is not int or obj["session"] != self.session:
                return False
            if path == "/remote/stop" and self.mode == "remote":
                self.session = self.ports.select("remote")
                self.remote_locked = True
                self.mobile_owner = None
                self.mobile_deadline = 0
                self.status = "STOPPED"
                return True
            seq = obj["seq"]
            if path == "/remote" and self.mode == "remote":
                if self.remote_locked:
                    return False
                if type(obj["held"]) is not bool:
                    raise ValueError("held")
                forward, turn = number("forward"), number("turn")
                if abs(forward) > 1 or abs(turn) > 1:
                    raise ValueError("joystick axis")
                mobile = "client" in obj
                client = obj.get("client")
                now = time.monotonic()
                if mobile:
                    if not isinstance(client, str) or not 12 <= len(client) <= 64:
                        raise ValueError("client")
                    if obj["held"]:
                        board_time = obj["board_time"]
                        if type(board_time) not in (int, float) or not 0 <= now - board_time < REMOTE_TTL:
                            return False
                        stamp = min(stamp, board_time)
                if now < self.mobile_deadline and client != self.mobile_owner:
                    return False
                if self.ports.remote(
                    self.session, seq, stamp, forward, turn * 0.55 if mobile else turn, obj["held"]
                ):
                    self.mobile_owner = client if mobile and obj["held"] else None
                    self.mobile_deadline = stamp + REMOTE_TTL if self.mobile_owner else 0
                    self.status = ("PHONE" if mobile else "GAMEPAD") if obj["held"] else "READY"
                    return True
            if path == "/intent" and self.mode == "vla":
                frame_id = obj["frame"]
                if type(frame_id) is not int:
                    raise ValueError("frame")
                item = next((p for p in self.latest if p[1] == frame_id), None)
                if item is None:
                    return False
                vx, wz, ttl = number("vx"), number("wz"), number("ttl_ms")
                if not 0 <= vx <= 0.25 or abs(wz) > 0.6 or not 0 < ttl <= 1000:
                    raise ValueError("velocity or ttl")
                if self.ports.vla(self.session, seq, item[2], ttl, vx, 0, wz):
                    self.status = "INTENT OK"
                    return True
            return False

    def _camera_loop(self):
        cam = None
        active = None
        seq = 0
        while not self.close_event.is_set():
            with self.lock:
                mode, token = self.mode, self.session
            if token != active:
                if cam is not None:
                    try:
                        print("Micro Duck: camera close begin", flush=True)
                        cam.close()
                        print("Micro Duck: camera close done", flush=True)
                    except Exception as error:
                        print("Micro Duck camera close:", error, flush=True)
                    cam = None
                active = token
                seq = 0
            if mode not in ("track", "vision", "vla"):
                self.close_event.wait(0.06)
                continue
            try:
                from maix import camera, image

                width, height = 160, 120
                if cam is None:
                    cam = camera.Camera(width, height, image.Format.FMT_RGB888)
                stamp = time.monotonic()
                frame = cam.read()
                if frame is None:
                    raise RuntimeError("no camera frame")
                seq += 1
                if mode == "track":
                    rgb, gray, sw, sh = sample_rgb3(frame.to_bytes(), width, height)
                    frame = None
                    edges = []
                    track = detect_track(
                        gray,
                        sw, sh, source=(width, height, 3),
                        edges=edges,
                        dark=self.config.get("dark_track") is True,
                        lookahead=float(self.config.get("lookahead", 0.58)),
                    )
                    with self.lock:
                        if token == self.session:
                            self.track_view = (stamp, rgb, sw, sh, tuple(edges))
                            self.ports.track(
                                token,
                                seq,
                                stamp,
                                bool(track),
                                3 * track.error_px if track else 0,
                                width,
                            )
                            self.status = (
                                f"E {track.error_px:+.1f} PX  ROW {track.row}"
                                if track
                                else "LINE LOST"
                            )
                elif mode == "vision":
                    center = self.red_detector(bytes(frame.to_bytes()), width, height)
                    with self.lock:
                        if token == self.session:
                            x, y = center if center is not None else (0.0, 0.0)
                            fresh = self.ports.vision(
                                token, seq, stamp, center is not None, x, y
                            )
                            self.status = (
                                (
                                    "CENTERED"
                                    if max(abs(x), abs(y)) <= 0.045
                                    else "TRACKING"
                                )
                                if center is not None and fresh
                                else "TARGET LOST"
                            )
                else:
                    jpeg = bytes(frame.to_jpeg(75).to_bytes())
                    with self.lock:
                        if token == self.session:
                            self.latest.append((token, seq, stamp, jpeg))
                            if self.status != "LAN ERROR" and not (
                                self.status == "INTENT OK" and self.ports.fresh()
                            ):
                                self.status = (
                                    "FRAME READY" if self.lan else "SET LAN TOKEN"
                                )
            except Exception as error:
                frame = None
                print("Micro Duck camera:", error, flush=True)
                if cam is not None:
                    try:
                        cam.close()
                    except Exception as close_error:
                        print("Micro Duck camera close:", close_error, flush=True)
                    cam = None
                with self.lock:
                    if token == self.session:
                        self.track_view = None
                        self.status = "CAMERA ERROR"
                        self.latest.clear()
                        if mode == "track":
                            seq += 1
                            self.ports.track(
                                token, seq, time.monotonic(), False, 0, 160
                            )
                        elif mode == "vision":
                            seq += 1
                            self.ports.vision(token, seq, time.monotonic(), False, 0)
                self.close_event.wait(1)
            frame = None
            self.close_event.wait(0.15 if mode == "vla" else 0.08)
        if cam is not None:
            cam.close()

    def _output_loop(self):
        while not self.close_event.is_set():
            if self.socket is not None:
                with self.lock:
                    command, twist_until = self.ports.sample_output()
                    packet = json.dumps(
                        {
                            "session": self.session,
                            "stamp": command.stamp,
                            "twist_until": twist_until,
                            **vars(command.twist),
                            "head_pitch": command.pose.head[1],
                            "head_yaw": command.pose.head[2],
                        }
                    ).encode("ascii")
                    try:
                        self.socket.sendto(packet, self.output_path)
                    except OSError:
                        self.command_link = "unavailable"
                    else:
                        self.command_link = "enqueued"
            self.close_event.wait(0.02)

    def close(self):
        self.select(None)
        self.close_event.set()
        if self.lan:
            self.lan.close()
        self.send_worker.join()
        if self.socket:
            self.socket.close()
        self.cam_worker.join(timeout=0.5)

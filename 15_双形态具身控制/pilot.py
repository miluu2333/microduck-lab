"""Single-owner, simulation-only control loop. Everything except inference is single threaded."""
from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import time
import re

import duck_env
import arena
from mapping import Mapper
from mini_vla import observe, predict
from pc_brain import Brain
from plant import make_plant, DT
from itinerary import Tour
from senses import limit, Gimbal, line, forward_range
import speech

FORMS = ("walk", "roll")
ENGINES = ("quick", "physics", "ft")
MODES = ("manual", "line", "look", "explore", "goal", "mission", "brain", "tour")
LEASE = 1.35
DRIVE_TTL = .25
CAMERA_SKIP = 5
MAX_SECONDS = {"mission": 120., "brain": 100., "goal": 150., "explore": 360.}
ZERO = (0., 0.)


def number(v):
    if type(v) not in (float, int) or not math.isfinite(v):
        raise ValueError("需要有限数值")
    return float(v)


class Pilot:
    def __init__(self, engine="quick", form="walk", brain=None):
        self.engine, self.form = engine, form
        self.robot = make_plant(engine, form)
        self.brain = brain if brain is not None else Brain()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pc-local")
        self.pending = None
        self.epoch, self.frame = 1, 0
        self.mode, self.owner, self.seq = "idle", "", 0
        self.log = deque(maxlen=14)
        self.recognizer = speech.Recognizer()
        self.availability = self.brain.status()
        self._init_world()

    def _init_world(self):
        self.world_id = self.epoch
        self.tour = None
        self.mapper = Mapper(tracking_margin=.14 if self.engine != "quick" else 0.)
        self.gimbal = Gimbal()
        self.trace = deque(maxlen=1000)
        self.v, self.w = ZERO
        self.pan = self.tilt = 0.
        self.lease = self.deadline = self.intent_until = 0.
        self.ticks = self.steps = 0
        self.reason = "已就绪，等待任务"
        self.goal, self.overlay = None, {}
        self.paused, self.fault = True, False
        self.meters, self.laps, self.winding = 0., 0, 0.
        self.provider, self.prompt, self.fusion = "rule", "", False
        self.backend, self.inference_ms = "", None
        self._sense(time.monotonic())
        self.note(self.reason)

    def note(self, text):
        self.log.appendleft([round(self.robot.state()["t"], 2), str(text)[:148]])

    def close(self):
        self.brain.reset()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.robot.close()

    def stop(self, reason="已停车，仿真暂停"):
        self.brain.reset()
        self.robot.hold()
        self.mode, self.owner = "idle", ""
        self.tour = None
        self.v, self.w = ZERO
        self.lease = self.intent_until = self.deadline = 0.
        self.epoch += 1
        self.reason, self.paused = reason, True
        self.overlay, self.goal = {}, None
        self.note(reason)

    def reset(self, engine, form):
        if self.owner:
            raise ValueError("先停车再切换形态或重置场地")
        if form not in FORMS or engine not in ENGINES:
            raise ValueError("未知形态或引擎")
        self.stop("仿真复位")
        if engine != self.engine or form != self.form:
            other = make_plant(engine, form)
            self.robot.close()
            self.robot = other
            self.engine, self.form = engine, form
        else:
            self.robot.reset()
        self._init_world()

    def _sense(self, now):
        s = self.robot.state()
        pose = [s[k] for k in ("x", "y", "yaw", "pan", "tilt")]
        self.sample_pose = tuple(pose)
        self.captured = now
        self.rgb = arena.camera(*pose)
        self.depth = arena.tof100(*pose)
        self.distance = forward_range(self.depth, s["tilt"])
        self.mapper.update(self.depth, *pose)
        if not self.trace or math.hypot(s["x"] - self.trace[-1][0], s["y"] - self.trace[-1][1]) >= .019:
            self.trace.append([round(s["x"], 4), round(s["y"], 4)])
        self.frame += 1

    def _take(self, client, seq, mode, now):
        if self.fault:
            raise ValueError("需复位仿真")
        if self.owner and self.owner != client:
            raise ValueError("另一台设备正在控制，停车后可接管")
        self.brain.reset()
        self.robot.hold()
        self.epoch += 1
        self.tour = None
        self.pivot_dir = self.pivot_steps = 0
        self.pivot_angle = self.pivot_ref = 0.
        self.owner, self.seq, self.mode = client, seq, mode
        self.started = now
        self.lease, self.deadline, self.intent_until = now + LEASE, 0., 0.
        self.v, self.w = ZERO
        self.pan, self.tilt = 0., -.24 if mode == "line" else 0.
        self.overlay, self.backend, self.inference_ms = {}, "", None
        self.gimbal = Gimbal()
        self.steps, self.loss, self.settled = 0, 0, 0
        self.winding, self.laps = 0., 0
        self.reason, self.paused = "已接管，等待新帧", False
        self.note({"manual":"手机遥控", "line":"赛道巡线", "look":"云台跟踪", "explore":"BFS 自主探索",
                   "goal":"地图导航", "mission":"寻找红色标志", "brain":"PC 推理", "pulse":"语音短动作"}[mode])

    def command(self, msg, now=None):
        now = time.monotonic() if now is None else now
        if not isinstance(msg, dict):
            raise ValueError("指令格式错误")
        op = msg.get("op")
        action = speech.parse(msg.get("text")) if op == "voice" else None
        if op == "stop" or action == "stop":
            self.stop()
            return
        client = msg.get("client")
        if not isinstance(client, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{8,64}", client):
            raise ValueError("请刷新设备会话")
        if msg.get("epoch") != self.epoch:
            raise ValueError("会话已变更，旧指令已丢弃")
        age = now - number(msg.get("stamp"))
        if not 0 <= age <= (.55 if op == "drive" else 1.25):
            raise ValueError("指令过期")
        seq = msg.get("seq")
        if type(seq) is not int or seq < 1 or seq > 2**52:
            raise ValueError("指令序号无效")
        if self.owner and (now >= self.lease or self.deadline and now >= self.deadline):
            self.stop("控制会话超时，已暂停")
            raise ValueError("请重新发起控制")
        if self.owner and client != self.owner:
            raise ValueError("另一台设备正在控制")
        if self.owner and seq <= self.seq:
            raise ValueError("重复或乱序指令")
        if op == "reset":
            self.reset(msg.get("engine", self.engine), msg.get("form", self.form))
            return
        if op in ("drive", "keep"):
            if not self.owner or now >= self.lease:
                raise ValueError("当前没有有效控制会话")
            if op == "drive":
                if self.mode != "manual" or now >= self.deadline:
                    raise ValueError("请重新按下摇杆")
                vx, wz = number(msg.get("vx")), number(msg.get("wz"))
                if vx < 0 and self.form == "walk" and self.engine != "quick":
                    self.v, self.w = ZERO
                    self.reason = "步行策略未标定倒退，可先转身"
                else:
                    self.v, self.w = limit(vx, .25), limit(wz, .55)
                    self.reason = "手机遥控"
                self.deadline = now + DRIVE_TTL
            self.lease, self.seq = now + LEASE, seq
            return
        if op == "voice":
            if action == "status":
                self.note("已查询当前状态")
                return
            if action in FORMS:
                self.reset(self.engine, action)
                return
            motion = {"forward": (.18, 0.), "back": (-.12, 0.), "left": (0., .52), "right": (0., -.52)}
            if action in motion:
                if action == "back" and self.engine != "quick" and self.form == "walk":
                    raise ValueError("步行模型未标定倒退")
                self._take(client, seq, "pulse", now)
                self.v, self.w = motion[action]
                # Timed actuation followed by a zero-command coast-down. The
                # roll gait takes longer to launch and has passive wheels.
                self.pulse_steps = (70 if self.engine != "quick" and self.form == "roll" else 36) if self.v else 42
                self.deadline = now + 3.6
                self.reason = "语音短动作 · " + msg["text"]
                return
            op, msg = "start", {"mode": action}
        if op != "start" or msg.get("mode") not in MODES:
            raise ValueError("不支持的任务")
        mode = msg["mode"]
        goal = None
        if mode == "goal":
            goal = number(msg.get("x")), number(msg.get("y"))
            if max(map(abs, goal)) >= 3.:
                raise ValueError("目标超出地图")
        if mode == "brain":
            provider = msg.get("provider")
            prompt = msg.get("prompt")
            if provider not in self.availability or not self.availability[provider]["available"]:
                raise ValueError("所选推理器未就绪")
            if not isinstance(prompt, str) or not (0 < len(prompt.strip()) <= 128):
                raise ValueError("请输入一条任务")
            self.provider, self.prompt = provider, prompt.strip()
            self.fusion = provider == "rua" and msg.get("fusion") is True
            if self.fusion and not self.availability["rua"].get("fusion_available"):
                raise ValueError("联动推理未就绪")
        if mode == "tour":
            if not self.availability["rua"].get("fusion_available"):
                raise ValueError("综合任务需要本机 VLA 和 VLM")
            s = self.robot.state()
            if self.owner or math.hypot(s["x"], s["y"]) > .05 or abs(s["yaw"]) > .2:
                raise ValueError("综合任务请先停车并复位到起点")
            self._take(client, seq, "line", now)
            self.tour = Tour((s["x"], s["y"]), since=s["t"])
            self.note(self.tour.label)
            return
        self._take(client, seq, mode, now)
        self.goal = goal
        if mode == "manual":
            self.deadline = now + DRIVE_TTL
        if mode == "brain":
            self.note(self.prompt)

    def _nav(self, s):
        plan = self.mapper.plan(s["x"], s["y"], s["yaw"], form=self.form, goal=self.goal)
        self.v, self.w, self.reason = plan["vx"], plan["wz"], plan["reason"]
        if self.engine == "ft" and self.form == "walk" and self.mode == "explore":
            # Walking turns translate slightly. Sweep the camera twice per
            # revolution to observe the inside of the arc, preserving unknowns.
            angle = self.mapper.survey_angle
            if angle is not None and self.v == 0. and self.w > 0.:
                self.pan = .08 * math.sin(2 * angle)
                self.w = min(self.w, .45)
            else:
                self.pan = 0.
        if self.tour:
            self.tour.regulate_return(self,s)
        if self.tour and self.tour.phase == "return" and self.reason == "已到达":
            self.tour.change(self, "settle")
            return
        if self.reason in ("可达前沿已探索", "已到达", "目标位于障碍或保护区", "目标暂不可达",
                            "当前位置不可达", "当前净空不足", "位置超出地图", "目标超出地图"):
            self.stop(self.reason)
        elif self.v == self.w == 0.:
            self.loss += 1
            if self.loss >= 16:
                self.stop(self.reason + "，已暂停")
        else:
            self.loss = 0

    def _mission(self, s):
        target = observe(self.rgb, 0)
        if target is None:
            self.overlay = {}
            self.settled = 0
            self._nav(s)
            if self.mode == "mission":
                self.reason = "寻找红标 · " + self.reason
            return
        err, width, dy = target
        self.overlay = {"marker": [(err + 1) * arena.CX, (dy + 1) * arena.CY]}
        action = predict("寻找红色标志并靠近后停稳", self.rgb, self.form, s)
        self.v, self.w = action["vx"], action["wz"]
        self.reason = "发现红标 · 跟踪靠近"
        # Bounded visual standoff; do not substitute an unknown depth for a reading.
        if self.distance is not None and self.distance < .68:
            self.v = 0.
        if self.v == 0 and abs(err) < .08 and (width > .22 or (self.distance or 99) < .68):
            self.settled += 1
            self.w = 0.
            self.reason = "红标近距确认"
            if self.settled >= 4:
                self.stop("已找到红色标志，任务结束")
        else:
            self.settled = 0

    def _submit_brain(self, s, now):
        if self.pending is not None:
            return
        state = dict(s, captured_at=self.captured, frame_id=self.frame, session=self.epoch,
                     session_expires_at=self.lease, obstacle_m=self.distance, rua_fusion=self.fusion)
        def infer(provider, prompt, rgb, form):
            result = self.brain.infer(provider, prompt, rgb, form, state)
            return result, time.monotonic()
        future = self.pool.submit(infer, self.provider, self.prompt, self.rgb.copy(), self.form)
        self.pending = self.epoch, self.captured, future

    def _poll_brain(self, now):
        if self.pending is None or not self.pending[2].done():
            return
        session, stamp, result = self.pending
        self.pending = None
        if self.mode != "brain" or session != self.epoch:
            return
        try:
            intent, finished = result.result()
            self.backend = str(intent.get("backend", ""))[:60]
            self.inference_ms = round(1000 * (finished - stamp))
            self.reason = str(intent["reason"])[:160]
            ttl = number(intent["ttl_ms"])
            self.intent_until = min(stamp + 1., finished + ttl * .001, self.lease)
            if not (0 < ttl <= 1000 and stamp <= now < self.intent_until):
                self.v, self.w = ZERO
                if ttl > 0:
                    self.reason = "推理已过期，等待新帧"
                return
            if number(intent.get("vy", 0)) != 0:
                raise ValueError("不支持横移")
            self.v, self.w = number(intent["vx"]), number(intent["wz"])
            if intent.get("skill") == "hold":
                self.v, self.w = ZERO
                if self.tour:
                    self.tour.accept_hold(self)
                else:
                    self.stop(self.reason)
        except Exception as e:
            self.stop("推理输出无效 · " + type(e).__name__)

    def _vision(self, now):
        self._sense(now)
        s = self.robot.state()
        if self.mode == "line":
            self.overlay = line(self.rgb, s["pan"], s["tilt"], self.form)
            self.v, self.w, self.reason = (self.overlay[k] for k in ("vx", "wz", "reason"))
            self.loss = 0 if self.overlay["ok"] else self.loss + 1
            if self.loss > 5:
                self.stop("连续丢线，已暂停")
        elif self.mode == "look":
            self.overlay = self.gimbal.lock(self.rgb, now)
            self.pan, self.tilt, self.reason = (self.overlay[k] for k in ("pan", "tilt", "reason"))
        elif self.mode in ("explore", "goal"):
            if self.steps % (2 * CAMERA_SKIP) == 0:
                self._nav(s)
        elif self.mode == "mission":
            self._mission(s)
        elif self.mode == "brain" and self.steps % (CAMERA_SKIP * 2) == 0:
            self._submit_brain(s, now)

    def tick(self, now=None):
        now = time.monotonic() if now is None else now
        self.ticks += 1
        self._poll_brain(now)
        if self.mode == "idle":
            return
        if now >= self.lease:
            self.stop("设备心跳超时，已暂停")
            return
        if self.deadline and now >= self.deadline:
            self.stop("短动作到时，仿真暂停" if self.mode == "pulse" else "摇杆指令超时，已暂停")
            return
        if now - self.started >= (260. if self.tour else MAX_SECONDS.get(self.mode, 1.e9)):
            self.stop("任务已到时，已暂停")
            return
        if self.steps % CAMERA_SKIP == 0:
            self._vision(now)
        if self.mode == "idle":
            return
        if self.mode == "pulse" and self.steps >= self.pulse_steps:
            self.v, self.w = ZERO
            self.reason = "短动作收速"
            coast = self.steps - self.pulse_steps
            minimum = 35 if self.engine != "quick" else 10
            self.settled = self.settled + 1 if abs(self.robot.state()["vx"]) < .03 else 0
            if coast >= minimum and self.settled >= 5:
                self.stop("短动作结束")
                return
        if self.mode == "brain" and now >= self.intent_until:
            self.v, self.w = ZERO
        if now - self.captured > .40:
            self.stop("相机帧已过期，已暂停")
            return
        self.v, self.w = limit(self.v, .25 if self.form == "roll" else .23), limit(self.w, .55)
        if self.form == "roll":
            self.v = max(-.15, self.v)
        if self.engine != "quick" and self.form == "walk":
            self.v = max(0., self.v)
        if self.v > 0 and self.distance is not None and self.distance < (.28 if self.form == "roll" else .23):
            self.stop("前方距离过近，已暂停")
            return
        previous = self.robot.state()
        if self.v < -.001:
            # Sim-only rear envelope, independent of the forward ToF camera.
            stop_at = (.20 if self.form == "roll" else .16) + .025
            margin = .29 if self.form == "roll" else .09
            dx, dy = math.cos(previous["yaw"]), math.sin(previous["yaw"])
            if any(arena.clearance(previous["x"] - i * margin * dx / 6,
                                   previous["y"] - i * margin * dy / 6) < stop_at for i in range(1,7)):
                self.stop("仿真后方净空不足，已暂停")
                return
        s = self.robot.step(self.v, 0., self.w, self.pan, self.tilt)
        self.steps += 1
        self.meters += math.hypot(s["x"] - previous["x"], s["y"] - previous["y"])
        if self.mode == "line":
            dyaw = s["yaw"] - previous["yaw"]
            self.winding += math.atan2(math.sin(dyaw), math.cos(dyaw))
            if (self.winding > (self.laps + 1) * math.tau - .48 and
                    previous["x"] < 0. <= s["x"] and abs(s["y"]) < .25):
                self.laps += 1
                self.note("已过起点，第 %d 圈" % self.laps)
        if self.tour and self.steps % CAMERA_SKIP == 1:
            self.tour.update(self, s)
        if self.mode in ("manual","pulse") and abs(self.v)<.005 and abs(self.w)>=.25:
            direction = math.copysign(1.,self.w)
            if direction != self.pivot_dir:
                self.pivot_steps = 0
                self.pivot_dir = direction
                self.pivot_angle = self.pivot_ref = 0.
            self.pivot_steps += 1
            dy = s["yaw"] - previous["yaw"]
            self.pivot_angle += direction * math.atan2(math.sin(dy),math.cos(dy))
            self.pivot_ref += abs(self.w) * DT
            if self.pivot_steps >= 200:
                self.stop("连续原地转向已达 4 秒，请松开后重按")
                return
            if self.pivot_steps % 60 == 0:
                if self.pivot_angle < .15 * self.pivot_ref:
                    self.stop("未达到预期转向，已暂停")
                    return
                self.pivot_angle = self.pivot_ref = 0.
        else:
            self.pivot_dir = 0
        radius = .20 if self.form == "roll" else .16
        if s["fallen"] or s.get("contact") or arena.clearance(s["x"], s["y"]) < radius:
            self.fault = bool(s["fallen"])
            self.stop("模型失稳，请复位" if self.fault else "仿真碰到场地保护边界，已暂停")

    def snapshot(self, now=None):
        s = self.robot.state()
        now = time.monotonic() if now is None else now
        return dict(stamp=now, epoch=self.epoch, world_id=self.world_id, owner=self.owner, mode=self.mode, form=self.form,
                    engine=self.engine, reason=self.reason, paused=self.paused, fault=self.fault,
                    frame=self.frame, pose=s, cmd=[self.v, self.w], pan=self.pan, tilt=self.tilt,
                    distance=self.distance, overlay=self.overlay, meters=round(self.meters, 3),
                    provider=self.provider, backend=self.backend, inference_ms=self.inference_ms,
                    tour=self.tour.label if self.tour else "",
                    frames_age_ms=max(0, round((now-self.captured)*1000)),
                    sources=self.availability, voice=bool(self.recognizer.path), laps=self.laps,
                    log=list(self.log)[:8], goal=self.goal, trace=list(self.trace))

    def map_data(self):
        return self.mapper.snapshot()


"""PC-only inference and tool orchestration. No board, serial port, or network."""
import importlib.util
import math
from numbers import Real
from pathlib import Path
import threading
import time

import duck_env  # expose the existing CV and ONNX packages
import numpy as np

from brain.markers import COLOURS, action, candidates, parse, skill
from brain.smol_vlm import ASSETS, LocalSmol, WEIGHTS

BRAIN = Path(__file__).resolve().with_name("brain")
PROVIDERS = ("rule", "vla", "rua", "vlm")


def _number(value):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)) or not math.isfinite(value):
        raise ValueError("需要有限数值")
    return float(value)


def _validate(result):
    if not isinstance(result, dict):
        raise ValueError("动作格式无效")
    vx, vy, wz = [_number(result[k]) for k in ("vx", "vy", "wz")]
    ttl = _number(result["ttl_ms"])
    if not (0 <= vx <= .25 and vy == 0 and abs(wz) <= .6 and 1 <= ttl <= 1000):
        raise ValueError("动作超出范围")
    if not isinstance(result["reason"], str):
        raise ValueError("动作原因无效")
    return dict(vx=vx, vy=vy, wz=wz, ttl_ms=int(ttl), reason=result["reason"][:180])


def _stop(reason, backend, **extra):
    return dict(vx=0., vy=0., wz=0., ttl_ms=0, reason=reason, backend=backend, ok=False, **extra)


def _status(label, available, description):
    return dict(backend=label, available=available, configured=available, description=description)


def _align_only(prompt):
    return "靠近" not in prompt and any(word in prompt.lower() for word in
                                        ("对准", "面向", "看向", "转向", "align", "face"))


class Brain:
    """One instance per simulator. Plugins are *trusted* in-process action callbacks.

    Each callback accepts (prompt, rgb, form, state) and returns the same five
    fields as infer(). Discard expired actions even when a callback runs slowly.
    """
    def __init__(self, *, vla=None, vlm=None, rua=None, clock=time.monotonic):
        self._plugins = {"vla": vla, "vlm": vlm, "rua": rua}
        if any(p is not None and not callable(p) for p in self._plugins.values()):
            raise TypeError("需要可调用的推理接口")
        self._clock = clock
        self._lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._model = None
        self._labels = []
        self._serial = 0
        self._task = None
        self._last_capture = None
        self._frame_id = None
        self._session = None
        self._held = False
        self._search_since = None
        self._settling = False
        self._slow_frames = 0
        self._error = None

    def status(self):
        cv = importlib.util.find_spec("cv2") is not None
        vla = cv and (BRAIN / "mini_vla.npz").is_file()
        vlm = cv and importlib.util.find_spec("onnxruntime") is not None and all(
            (WEIGHTS / file).is_file() for file in ASSETS)
        modes = {
            "rule": _status("rgb_rule", cv, "RGB 色块定位与几何控制"),
            "vla": _status("mini_vla", vla, "本机视觉语言模板条件模仿策略"),
            "rua": _status("local_skills", cv, "本机技能编排，可联动 SmolVLM 和 mini_vla，未运行小米模型"),
            "vlm": _status("SmolVLM-256M-Q4", vlm, "本机 ONNX 视觉问答确认颜色，几何控制"),
        }
        if self._error:
            modes["vlm"].update(available=False, description=self._error)
        for name, cb in self._plugins.items():
            if cb is not None:
                modes[name] = _status("custom_" + name, True, "显式注入的程序内回调")
        modes["rua"]["fusion_available"] = (cv and not self._error and vlm and modes["vla"]["available"]
                                           and self._plugins["rua"] is None)
        return modes

    def warmup(self):
        """Initialize ONNX sessions without capturing a frame or issuing actions."""
        with self._model_lock:
            if self._model is None:
                try:
                    self._model = LocalSmol()
                    self._error = None
                except Exception as e:
                    self._error = "SmolVLM 加载失败 " + type(e).__name__
                    raise
        return self._model

    def reset(self):
        """Cancel outstanding calls and release the completed-task latch."""
        with self._lock:
            self._serial += 1
            self._task = None
            self._last_capture = None
            self._frame_id = None
            self._session = None
            self._held = False
            self._search_since = None
            self._settling = False
            self._slow_frames = 0

    def _recognise(self, rgb, candidate):
        # Cache anonymous visual semantics only. Always use THIS frame's box and bearing.
        model = self.warmup()
        with self._model_lock:
            now = self._clock()
            self._labels = [entry for entry in self._labels if 0 <= now - entry[0] <= 20.]
            for _, signature, vote in self._labels:
                if max(abs(a-b) for a, b in zip(signature, candidate.signature)) < .015:
                    return dict(vote, cached=True)
            vote = model.classify(candidate.crop(rgb))
            self._labels = (self._labels + [(self._clock(), candidate.signature, vote)])[-8:]
            return dict(vote, cached=False)

    def _policy(self, prompt, rgb, form, state):
        cb = self._plugins["vla"]
        if cb is None:
            from mini_vla import predict
            cb = predict
        return cb(prompt, rgb, form, state)

    def _tools(self, provider, prompt, form, rgb, state, cmd, target, held, fusion):
        meta = {}
        if held and provider == "rua":
            return action("任务已完成，保持停车", skill="hold"), meta
        found = None
        if cmd == "target":
            for candidate in candidates(rgb):
                if provider == "vlm" or fusion:
                    vote = self._recognise(rgb, candidate)
                    meta["vlm"] = vote
                    if vote["score"] < .60 or vote["answer"] != target:
                        continue
                elif candidate.color != target:
                    continue
                found = candidate
                meta["bbox"] = list(candidate.box)
                break
        result = skill(cmd, target, found, form, state)
        align_only = _align_only(prompt)
        # The simulated passive wheels lose drive when align/approach alternate at 5 Hz.
        # Keep steering during small corrections. Large offsets still require a pivot.
        if (state.get("gait") == "roll" and result["skill"] == "align" and
                not align_only and abs(result["wz"]) < .34):
            result = action("滑行微调方向", vx=.18, wz=.72*result["wz"], skill="approach")
        if align_only and result["skill"] == "approach":
            result = action("已对准，停车", skill="hold")
        name = result["skill"]
        if fusion and found is not None and name in ("align", "approach"):
            # Match visual selection with mini_vla's trained colour slot.
            if found.color != target:
                return action("视觉模型与色块不一致，停车", skill="pause"), meta
            learned = self._policy(prompt, rgb, form, state)
            checked = _validate(learned)
            # A tool may reduce the action, never widen the planner's motion envelope.
            if name == "align":
                checked["vx"] = 0.
                if checked["wz"] * result["wz"] <= 0.:
                    return action("转向判断不一致，停车", skill="pause"), meta
            checked["reason"] = "SmolVLM 确认 · 模仿策略" + ("对准" if name == "align" else "靠近")
            result = dict(checked, skill=name)
            meta["policy"] = "custom_vla" if self._plugins["vla"] else "mini_vla"
        if provider == "rua":
            meta["tools"] = (["observe", "SmolVLM"] if "vlm" in meta else ["observe"])
            if "policy" in meta:
                meta["tools"].append(meta["policy"])
            meta["tools"].append(result["skill"])
            result["reason"] = "技能编排 · " + result["reason"]
        elif "vlm" in meta:
            result["reason"] = "SmolVLM " + meta["vlm"]["answer"] + " · " + result["reason"]
        return result, meta

    def _settle(self, intent, metadata, state, marker):
        """Confirm MuJoCo forward velocity after a near-target stop, before Pilot pauses."""
        proximity = state.get("obstacle_m")
        offset, width = marker if marker else (1., 0.)
        near = width >= .25 or (width >= .215 and abs(offset) < .25)
        if (near or self._settling) and (width < .18 or (proximity is not None and proximity > .72)):
            self._slow_frames = 0
            intent.update(vx=0., vy=0., wz=0., reason="近距证据不足，停车等待视觉与测距一致")
            metadata["skill"] = "pause"
            return
        if near:
            self._settling = True
        if not self._settling:
            if metadata.get("skill") == "hold":
                metadata["skill"] = "pause"
                intent["reason"] = "当前输出为零，尚未确认近距"
            return
        self._slow_frames = self._slow_frames + 1 if abs(_number(state["vx"])) <= .035 else 0
        confirmed = self._slow_frames >= 3
        intent.update(vx=0., vy=0., wz=0.,
                      reason="近距停车，已连续确认低速" if confirmed else "已近目标，等待速度下降")
        metadata["skill"] = "hold" if confirmed else "settle"

    def infer(self, provider, prompt, rgb, form, state):
        """Return a bounded, fresh intent. Only same-process monotonic timestamps are accepted."""
        start = self._clock()
        with self._lock:
            self._serial += 1
            serial = self._serial
        backend = "stop"
        try:
            if provider not in PROVIDERS or form not in ("walk", "roll"):
                raise ValueError("未知模式")
            if not isinstance(state, dict) or not isinstance(prompt, str) or not 0 < len(prompt) <= 256:
                raise ValueError("指令或状态无效")
            cmd, target = parse(prompt)
            if cmd == "stop" or state.get("stop") or state.get("emergency") or state.get("estop"):
                self.reset()
                return _stop("收到停止指令", backend)
            prompt = prompt.strip()
            fusion = provider == "rua" and (state.get("rua_fusion") is True or prompt.startswith("联动"))
            if fusion:
                prompt = prompt.removeprefix("联动").strip(" ，")
            mode = self.status()[provider]
            policy_name = "custom_vla" if self._plugins["vla"] else "mini_vla"
            backend = "local_skills+SmolVLM+" + policy_name if fusion else mode["backend"]
            if not mode["available"] or (fusion and not mode["fusion_available"]):
                return _stop("推理后端未就绪", backend)
            if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or (
                    rgb.shape[2] != 3 or min(rgb.shape[:2]) < 20 or rgb.size > 24_000_000):
                raise ValueError("需要 RGB888 图像")
            for field in ("x", "y", "yaw", "pan", "tilt", "obstacle_m", "vx"):
                if state.get(field) is not None:
                    _number(state[field])
            if any(state.get(key, "monotonic") != "monotonic" for key in ("clock", "clock_domain")):
                raise ValueError("时钟域不明")
            captured = _number(state.get("captured_at", start))
            frame_ttl = _number(state.get("ttl_ms", 1000))
            deadline = min(captured + min(1000, frame_ttl)*.001,
                           _number(state.get("session_expires_at", captured + 1.)))
            if captured > start or start >= deadline:
                return _stop("帧时间无效或会话过期", backend)
            session = state.get("session", "")
            frame_id = state.get("frame_id")
            if frame_id is not None and (type(frame_id) is not int or frame_id < 0):
                raise ValueError("帧序号无效")
            task = (provider, form, prompt, session, fusion)
            with self._lock:
                if serial != self._serial:
                    return _stop("已取消", backend)
                if session != self._session:
                    self._frame_id = self._last_capture = None
                    self._session = session
                if frame_id is not None and self._frame_id is not None and frame_id <= self._frame_id:
                    return _stop("重复帧或乱序帧", backend)
                if self._last_capture is not None and captured < self._last_capture:
                    return _stop("帧时间倒退", backend)
                self._last_capture = captured
                if frame_id is not None:
                    self._frame_id = frame_id
                if task != self._task:
                    self._task = task
                    self._held = False
                    self._search_since = None
                    self._settling = False
                    self._slow_frames = 0
                held = self._held
            metadata = {}
            img, snapshot = rgb.copy(), dict(state)
            cb = self._plugins.get(provider)
            if cb is not None:
                raw = cb(prompt, img, form, snapshot)
            elif provider == "vla":
                raw = self._policy(prompt, img, form, snapshot)
                if raw["vx"] == raw["wz"] == 0.:
                    metadata["skill"] = "hold"
            elif cmd == "unknown" or ((provider == "vlm" or fusion) and cmd != "target"):
                return _stop("请输入受支持的完整指令", backend)
            else:
                raw, metadata = self._tools(provider, prompt, form, img, snapshot, cmd, target, held, fusion)
                metadata["skill"] = raw["skill"]
            intent = _validate(raw)
            physical_approach = (cb is None and cmd == "target" and state.get("vx") is not None
                                 and state.get("gait") in ("pose", "walk", "roll")
                                 and not _align_only(prompt))
            marker = None
            if physical_approach:
                if provider == "vla":
                    from mini_vla import observe
                    obs = observe(img, tuple(COLOURS).index(target))
                    if obs is not None:
                        marker = obs[:2]
                elif "bbox" in metadata:
                    x, _, width, _ = metadata["bbox"]
                    marker = ((2*x+width)/img.shape[1]-1., width/img.shape[1])
            now = self._clock()
            remaining = math.floor(1000 * (min(deadline, captured + intent["ttl_ms"]/1000.) - now))
            metadata["elapsed_ms"] = round((now-start)*1000, 1)
            with self._lock:
                if serial != self._serial:
                    return _stop("推理已被更新的指令取消", backend)
                if remaining <= 0 or now < start:
                    return _stop("推理已超时，等待新帧", backend, **metadata)
                if physical_approach:
                    self._settle(intent, metadata, state, marker)
                    if metadata.get("tools"):
                        metadata["tools"][-1] = metadata["skill"]
                if provider == "rua":
                    if metadata.get("skill") == "search":
                        if self._search_since is None:
                            self._search_since = now
                        if now - self._search_since >= 20.:
                            self._held = True
                            return _stop("搜索超时，已停车", backend)
                    else:
                        self._search_since = None
                    if metadata.get("skill") == "hold":
                        self._held = True
                if intent["vx"] > 0 and state.get("obstacle_m") is not None and state["obstacle_m"] <= .40:
                    return _stop("前方障碍，已停车", backend, **metadata)
            intent.update(backend=backend, ok=True, ttl_ms=remaining, **metadata)
            return intent
        except Exception as e:
            detail = str(e)[:96] if isinstance(e, ValueError) else type(e).__name__
            return _stop("推理已停止 · " + detail, backend)


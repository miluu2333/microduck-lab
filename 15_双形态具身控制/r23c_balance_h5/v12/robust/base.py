"""Frozen 61→14 actors shared by MJLab and the independent R23C simulator."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .protocol import BASE_SHA, SHAPE

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_SHA = "d3462d298404693970c270bb21caf96fbb2317c1a63f1063ff239a59ccb8cfac"
MODELS = {
    "hd1910": (
        Path("logs/hd1910_ref/policy.onnx"),
        "40f7af33cc67218a9b5dc8c8daa4dc0c52260dfcbb76d8a71f66335cd254dec2",
    ),
    "mud": (Path("v12/checkpoints/v12_allterrain_mud_3050.onnx"), BASE_SHA),
    "official": (Path("v12/exported/base.onnx"), OFFICIAL_SHA),
    "velstand": (
        Path("teachers/velstand.onnx"),
        "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a",
    ),
}
AXES = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
OBSERVATIONS = (
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "actions",
    "command",
    "head_command",
    "body_command",
)


def r23c_limits():
    from xml.etree import ElementTree

    path = ROOT / "model" / "robot.xml"
    robot = ElementTree.parse(path)
    result = {
        j.attrib["name"]: tuple(map(float, j.attrib["range"].split()))
        for j in robot.iterfind(".//worldbody//joint[@range]")
    }
    if len(result) != 14:
        raise RuntimeError("unexpected R23C joint table")
    return result


def model_path(name):
    rel, expected = MODELS[name]
    for root in (ROOT, ROOT.parent / "r23c_refined"):
        f = root / rel
        if f.is_file() and sha256(f.read_bytes()).hexdigest() == expected:
            return f
    raise FileNotFoundError(f"missing verified {name} ONNX {expected} at {rel}")


class Frozen:
    """Use the exported normalization and verify layout before applying commands."""

    def __init__(self, name="mud"):
        source = model_path(name)
        self.digest = MODELS[name][1]
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        for t in ("intra", "inter"):
            opt.add_session_config_entry(f"session.{t}_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(source), opt, providers=["CPUExecutionProvider"])
        (x,) = self.session.get_inputs()
        (y,) = self.session.get_outputs()
        meta = self.session.get_modelmeta().custom_metadata_map
        if (
            (x.shape[-1], y.shape[-1]) != SHAPE
            or tuple(meta["joint_names"].split(",")) != AXES
            or tuple(meta["observation_names"].split(",")) != OBSERVATIONS
            or float(meta["action_scale"]) != 1
            or meta["command_names"] != "twist,head_pose,body_pose"
        ):
            raise ValueError("unexpected VelStand actor contract")
        self.home = np.fromstring(meta["default_joint_pos"], sep=",")
        self.single = x.shape[0] == 1
        self.key = x.name

    def predict(self, x):
        if self.single and len(x) > 1:
            out = np.concatenate([self.session.run(None, {self.key: row[None]})[0] for row in x])
        else:
            out = self.session.run(None, {self.key: x})[0]
        if out.shape != (len(x), 14) or not np.isfinite(out).all():
            raise FloatingPointError("base command")
        return out


def check_stop():
    for root in (ROOT, ROOT.parent / "r23c_refined"):
        for name in ("STOP", "PAUSE", "v12/STOP", "v12/PAUSE"):
            if (root / name).exists():
                raise InterruptedError(f"stopping at {root / name}, last complete block retained")


V11_SHA = "73a33304152051797de3b0e75655a661cbf90c01a6948ec3b7cf50d8a5a426bb"


class RiseReference:
    """Frozen R23C V11R. Independent 36-value recurrent state in each simulation."""

    def __init__(self, n):
        from actor import RecurrentDuck

        model = ROOT / "checkpoints/r23c_v11.onnx"
        if sha256(model.read_bytes()).hexdigest() != V11_SHA:
            raise ValueError("V11R mismatch")
        self.reader = RecurrentDuck(model)
        if tuple(self.reader.joints) != AXES or self.reader.width != 36:
            raise ValueError("V11R axis/memory mismatch")
        self.n = n
        self.reset()

    def reset(self):
        self.mem = np.zeros((self.n, 36), dtype=np.float32)

    def predict(self, actor, home):
        if actor.shape != (self.n, 61):
            raise ValueError("missing VelStand actor inputs")
        z = actor[:, :34].copy()
        # Transfer q minus the (slightly different) home, not absolute targets.
        z[:, 6:20] += home - self.reader.home
        goals = np.empty((self.n, 14), dtype=np.float32)
        for i in range(self.n):
            u, next_memory = self.reader.net.run(
                None, {"obs": z[i : i + 1], "memory": self.mem[i : i + 1]}
            )
            self.mem[i] = next_memory[0]
            goals[i] = u[0] - home
        if not (np.isfinite(goals).all() and np.isfinite(self.mem).all()):
            raise FloatingPointError("non-finite rise reference")
        return goals

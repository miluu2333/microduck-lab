"""Velocity input for the board's stance/gait loop, separate from the joint bus."""

from dataclasses import replace
import json
import math
from pathlib import Path
import socket
import time
from core.types import Command, Pose, Twist, clamp
from head_tracking import PITCH_LIMIT, YAW_LIMIT


class GaitInput:
    def __init__(self, path, ttl=0.12):
        if not 0 < ttl <= 0.25:
            raise ValueError("ttl must be in (0, .25] seconds")
        self.path = Path(path)
        self.ttl = ttl
        self.last_stamp = float("-inf")
        self.twist_until = self.last_stamp
        self.latest = Command()
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            # The caller owns the containing directory. Do not overwrite another listener.
            self.socket.bind(str(self.path))
            self.socket.setblocking(False)
        except OSError:
            self.socket.close()
            raise

    def sample_command(self):
        for _ in range(24):
            try:
                message = self.socket.recv(1024)
            except BlockingIOError:
                break
            try:
                data = json.loads(message)
                stamp = float(data["stamp"])
                twist_until = float(data.get("twist_until", stamp + self.ttl))
                vx, vy, wz = (float(data[key]) for key in ("vx", "vy", "wz"))
                pitch = float(data.get("head_pitch", 0.0))
                yaw = float(data.get("head_yaw", 0.0))
                if not all(math.isfinite(x) for x in (stamp, twist_until, vx, vy, wz, pitch, yaw)):
                    continue
            except (ValueError, KeyError, TypeError, OverflowError):
                continue
            if self.last_stamp < stamp <= time.monotonic():
                self.last_stamp = stamp
                self.twist_until = min(twist_until, stamp + self.ttl)
                self.latest = Command(
                    twist=Twist(vx, vy, wz).clamped(),
                    pose=Pose(
                        head=(
                            0.0,
                            clamp(pitch, -PITCH_LIMIT, PITCH_LIMIT),
                            clamp(yaw, -YAW_LIMIT, YAW_LIMIT),
                            0.0,
                        )
                    ),
                    stamp=stamp,
                )
        now = time.monotonic()
        if now >= self.last_stamp + self.ttl:
            return Command()
        if now >= self.twist_until and self.latest.twist != Twist():
            self.latest = replace(self.latest, twist=Twist())
        return self.latest

    def sample(self):
        """Compatibility for velocity-only callers."""
        return self.sample_command().twist

    def apply_velstand(self, observation):
        """Write the 13 command slots of a mutable, flat 61-element observation."""
        if len(observation) != 61:
            raise ValueError("expected a 61-element velstand observation")
        command = self.sample_command()
        observation[48:61] = (
            command.twist.vx,
            command.twist.vy,
            command.twist.wz,
            *command.pose.head,
            *command.pose.body,
        )
        return command

    def close(self):
        if self.socket.fileno() >= 0:
            self.socket.close()
            self.path.unlink(missing_ok=True)

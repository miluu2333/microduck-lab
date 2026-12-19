"""Non-blocking input ports. A capture ticket uses the board monotonic clock.

Call select on handover. Give its session token to that producer only. Call
sample from the gait scheduler. The touchscreen build only displays the result.
"""

import math
import secrets
import time
from threading import Lock
from core.types import Command, Pose, Twist
from head_tracking import HeadTracker


REMOTE_TTL = 0.25


class Ports:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = Lock()
        self.token = secrets.randbits(40)
        self.select(None)

    def select(self, source):
        if source not in (None, "remote", "vla", "vision", "voice", "track"):
            raise ValueError("unknown source")
        with self.lock:
            self.token += 1
            self.source = source
            self.sequence = -1
            self.deadline = 0
            self.command = Twist()
            self.head = HeadTracker()
            return self.token

    def _publish(self, source, session, seq, stamp, ttl, command):
        with self.lock:
            if (
                self.source != source
                or session != self.token
                or type(seq) is not int
                or seq <= self.sequence
            ):
                return False
            now = self.clock()
            self.sequence = seq
            values = (stamp, ttl, command.vx, command.vy, command.wz)
            if not all(
                isinstance(x, (int, float)) and math.isfinite(x) for x in values
            ) or not (stamp <= now < stamp + ttl):
                self.deadline = 0
                return False
            self.command = command.clamped()
            self.deadline = stamp + ttl
            return True

    def remote(self, session, seq, stamp, forward, turn, held):
        """Normalized joystick; forward and left turn are positive."""
        twist = Twist(0.25 * forward, 0, turn) if held else Twist()
        return self._publish("remote", session, seq, stamp, REMOTE_TTL, twist)

    def vla(self, session, seq, capture_stamp, ttl_ms, vx, vy, wz):
        """PC echoes a board frame id; adapter resolves it to capture_stamp."""
        ttl = min(ttl_ms / 1000.0, 1.0)
        return self._publish("vla", session, seq, capture_stamp, ttl, Twist(vx, vy, wz))

    # Compatibility for existing v0.2 callers.
    vra = vla

    def voice(self, session, seq, stamp, word):
        """One recognized utterance grants at most one short movement."""
        commands = {
            "前进": Twist(0.12, 0, 0),
            "左转": Twist(0, 0, 0.4),
            "右转": Twist(0, 0, -0.4),
            "停止": Twist(),
        }
        return self._publish(
            "voice", session, seq, stamp, 0.5, commands.get(word, Twist())
        )

    def vision(self, session, seq, capture_stamp, found, offset, vertical=0.0):
        """Positive offsets mean right and down in the camera image."""
        with self.lock:
            if (
                self.source != "vision"
                or session != self.token
                or type(seq) is not int
                or seq <= self.sequence
            ):
                return False
            self.sequence = seq
            if not found:
                return True
            return self.head.update(capture_stamp, offset, vertical, self.clock())

    def track(self, session, seq, stamp, found, error_px, width):
        """Positive lateral image error turns the robot to its right."""
        goal = Twist()
        if found and width >= 24 and math.isfinite(error_px):
            offset = error_px / ((width - 1) / 2)
            if abs(offset) <= 1:
                turn = (
                    0.0 if abs(error_px) <= 2 else max(-0.55, min(0.55, -offset * 1.4))
                )
                goal = Twist(0.23 if abs(offset) <= 0.45 else 0.0, 0, turn)
        return self._publish("track", session, seq, stamp, 0.25, goal)

    def fresh(self):
        with self.lock:
            return self.clock() < self.deadline

    def sample_command(self):
        return self.sample_output()[0]

    def sample_output(self):
        """Return the command and its source velocity deadline under the same lock."""
        with self.lock:
            now = self.clock()
            if self.source == "vision":
                return Command(pose=self.head.pose(now), source="vision", stamp=now), now
            active = now < self.deadline
            return (
                Command(
                    twist=self.command if active else Twist(),
                    source=self.source or "idle",
                    stamp=now,
                ),
                self.deadline if active else now,
            )

    def sample(self):
        return self.sample_command().twist

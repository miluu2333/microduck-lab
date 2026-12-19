"""Turn the head toward the center of a color target while standing."""

from math import copysign, isfinite
from core.types import Pose, clamp

YAW_LIMIT = 0.42
PITCH_LIMIT = 0.28


class HeadTracker:
    ttl = 0.25
    recenter_rate = 0.45

    def __init__(self):
        self.stamp = float("-inf")
        self.yaw = self.pitch = 0.0

    def update(self, stamp, x, y, now):
        if not all(isfinite(value) for value in (stamp, x, y)):
            return False
        if not self.stamp < stamp <= now < stamp + self.ttl or max(abs(x), abs(y)) > 1:
            return False
        pitch, yaw = self.pose(now).head[1:3]
        dt = min(0.08, stamp - self.stamp)
        # Positive head yaw looks left. Positive head pitch looks down.
        self.yaw = self._axis(yaw, -x, dt, YAW_LIMIT)
        self.pitch = self._axis(pitch, y, dt, PITCH_LIMIT)
        self.stamp = stamp
        return True

    @staticmethod
    def _axis(angle, error, dt, limit):
        if abs(error) <= 0.045:
            return angle
        rate = clamp(1.2 * error, -0.60, 0.60)
        return clamp(angle + rate * dt, -limit, limit)

    def pose(self, now):
        relaxation = max(0.0, now - self.stamp - self.ttl) * self.recenter_rate
        pitch = copysign(max(0.0, abs(self.pitch) - relaxation), self.pitch)
        yaw = copysign(max(0.0, abs(self.yaw) - relaxation), self.yaw)
        return Pose(head=(0.0, pitch, yaw, 0.0))

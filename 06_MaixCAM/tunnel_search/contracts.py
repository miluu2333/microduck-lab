"""Independent, simulation-first tunnel search. No motor bus access."""
from dataclasses import dataclass
from typing import Protocol
import re

HEADINGS = ('N', 'E', 'S', 'W')


def opposite(port):
    return HEADINGS[(HEADINGS.index(port) + 2) % 4]


# Normalize only script variants of supported command words, not semantics.
SCRIPT_VARIANTS = str.maketrans('尋紅標誌並隧裏詢狀態務', '寻红标志并隧里询状态务')

def parse_command(text):
    text = text.translate(SCRIPT_VARIANTS)
    text = re.sub(r'[\s。！!，,]+', '', text)
    if text in {'查询状态', '报告状态'}:
        return 'status'
    if text in {'停止', '停止探索', '取消任务'}:
        return 'stop'
    if text in {'找红色标志', '寻找红色标志', '探索并寻找红色标志', '在黑暗隧道中探索并寻找红色标志'}:
        return 'red_marker'
    raise ValueError('unsupported or ambiguous command')


@dataclass(frozen=True)
class Reading:
    seq: int
    age_s: float
    valid: bool
    floor_ok: bool
    width_m: float
    clearance_m: float

    def state(self):
        if not self.valid or not 0 <= self.age_s <= .25:
            return 'unknown'
        if not 0 <= self.width_m < 20 or not 0 <= self.clearance_m < 20:
            return 'unknown'
        if not self.floor_ok or self.width_m < .34 or self.clearance_m < .25:
            return 'blocked'
        return 'clear'


@dataclass(frozen=True)
class Frame:
    seq: int
    age_s: float
    w: int
    h: int
    rgb: bytes


@dataclass(frozen=True)
class Station:
    marker: str | None
    exits: dict[str, Reading]


@dataclass(frozen=True)
class Ack:
    moved: bool
    arrived: bool
    x_m: float
    y_m: float


class Field(Protocol):
    def scan(self) -> Station: ...
    def next_depth(self, port: str) -> Reading: ...
    def advance_one(self, port: str, depth_seq: int) -> Ack: ...
    def frame(self) -> Frame | None: ...
    def stop(self) -> None: ...

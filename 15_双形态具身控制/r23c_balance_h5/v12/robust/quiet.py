"""Portable R23C pacing. Only an explicit shared-PC run may omit a Windows sensor."""

from __future__ import annotations

import ctypes as ct
import os
import re
import time
from pathlib import Path

from .base import check_stop

SENSOR = None
SHARED_PC = False
MIB = 1024**2


def thermal():
    if SENSOR is None:
        return None
    try:
        if not 0 <= time.time() - SENSOR.stat().st_mtime <= 70:
            return None
        match = re.search(r"^CPU ([\d.]+) °C", SENSOR.read_text("utf-8-sig"), re.MULTILINE)
        temp = float(match[1])
        return temp if 0 < temp < 130 else None
    except (OSError, TypeError, ValueError):
        return None


def memory():
    """Available physical MB, commit headroom MB, process peak working set MB."""
    if os.name != "nt":
        import resource

        return None, None, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    k = ct.windll.kernel32
    m = (ct.c_uint64 * 8)()
    m[0] = ct.sizeof(m)
    if not k.GlobalMemoryStatusEx(m):
        raise ct.WinError()
    # PROCESS_MEMORY_COUNTERS, x64 process.
    c = (ct.c_uint64 * 9)()
    if ct.sizeof(ct.c_void_p) != 8 or not ct.windll.psapi.GetProcessMemoryInfo(
        ct.c_void_p(-1), ct.byref(c), ct.sizeof(c)
    ):
        raise ct.WinError()
    return m[2] / MIB, m[4] / MIB, c[1] / MIB


def system_ticks():
    if os.name != "nt":
        return None
    i, k, u = (ct.c_uint64() for _ in range(3))
    if not ct.windll.kernel32.GetSystemTimes(ct.byref(i), ct.byref(k), ct.byref(u)):
        raise ct.WinError()
    return i.value, k.value + u.value


def restrict():
    """Apply the existing single-core idle preset before loading a local simulation."""
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[name] = "1"
    from common import one

    one()
    check_stop()


class Budget:
    def __init__(self, share=0.30):
        if SHARED_PC and (share > 0.10 or SENSOR is not None):
            raise ValueError('Shared PC must use <= 10% of one CPU core, with no configured sensor')
        if not 0 < share <= 0.50:
            raise ValueError("expected at most half of one logical core")
        self.start = self.last = time.monotonic()
        self.cpu0 = self.last_cpu = time.process_time()
        self.share = share
        self.ticks = system_ticks()
        self.temp = thermal()
        self.busy = 0.0
        self.next_read = self.next_sensor = 0.0
        self.hot = self.low = False
        self.good = None
        self.min_mem = self.min_commit = None
        self.max_temp = None
        self.peak = 0.0
        self.paused = 0.0
        self.pause_counts = {}
        self.pause_times = {}
        self.last_notice = ""
        self.check()

    def sample(self, now):
        free, commit, peak = memory()
        self.free, self.commit = free, commit
        self.peak = max(self.peak, peak)
        if free is not None:
            self.min_mem = min(self.min_mem or free, free)
            self.min_commit = min(self.min_commit or commit, commit)
            if min(free, commit) < 4096:
                self.low = True
            if self.low:
                if min(free, commit) >= 5120:
                    if self.good is None:
                        self.good = now
                    if now - self.good >= 15:
                        self.low = False
                        self.good = None
                else:
                    self.good = None
        if now >= self.next_sensor:
            self.next_sensor = now + 3
            self.temp = thermal()
            if self.temp is not None:
                self.max_temp = max(self.max_temp or 0, self.temp)
                self.hot = self.temp >= (81 if self.hot else 90)
        stamp = system_ticks()
        if stamp is not None and stamp[1] > self.ticks[1]:
            self.busy = 1 - (stamp[0] - self.ticks[0]) / (stamp[1] - self.ticks[1])
        self.ticks = stamp
        self.next_read = now + 0.65

    def check(self):
        now = time.monotonic()
        if now >= self.next_read:
            self.sample(now)
        while True:
            check_stop()
            reason = (
                "RAM"
                if self.low
                else "CPU temperature"
                if self.hot
                else "sensor"
                if self.temp is None and (SENSOR is not None or (os.name == "nt" and not SHARED_PC))
                else "desktop busy"
                if self.busy >= 0.88
                else ""
            )
            if reason != self.last_notice:
                if reason:
                    self.pause_counts[reason] = self.pause_counts.get(reason, 0) + 1
                detail = (
                    f"RAM {self.free:.0f} MiB, commit free {self.commit:.0f} MiB"
                    if self.free is not None
                    else ""
                )
                print(
                    "quiet:", reason or "resuming", detail, f"CPU {self.busy:.0%}", self.temp, flush=True
                )
                self.last_notice = reason
            if not reason:
                break
            time.sleep(1.0)
            interval = time.monotonic() - now
            self.paused += interval
            self.pause_times[reason] = self.pause_times.get(reason, 0.0) + interval
            now = time.monotonic()
            self.sample(now)
        t = self.temp or 0
        share = min(
            self.share,
            0.09
            if self.busy >= 0.75 or t >= 86
            else 0.17
            if self.busy >= 0.62 or t >= 80
            else self.share,
        )
        used = time.process_time() - self.last_cpu
        if used >= 0.032:
            time.sleep(max(0, min(0.8, used / share - (now - self.last))))
            self.last, self.last_cpu = time.monotonic(), time.process_time()

    def stats(self):
        wall = time.monotonic() - self.start
        cpu = time.process_time() - self.cpu0
        self.peak = max(self.peak, memory()[2])
        return {
            "worlds": 1,
            "cpu_seconds": round(cpu, 2),
            "elapsed_s": round(wall, 2),
            "avg_logical_cores": round(cpu / max(wall, 0.001), 4),
            "n_logical": os.cpu_count(),
            "duty_limit": self.share,
            "min_free_mib": int(self.min_mem) if self.min_mem is not None else None,
            "min_commit_mib": int(self.min_commit) if self.min_commit is not None else None,
            "peak_working_set_mib": round(self.peak, 1),
            "max_sampled_c": self.max_temp,
            "paused_s": round(self.paused, 2),
            "pauses": dict(self.pause_counts),
            "seconds_by_reason": {k: round(v, 2) for k, v in self.pause_times.items()},
        }

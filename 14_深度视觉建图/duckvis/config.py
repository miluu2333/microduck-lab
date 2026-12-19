"""配置：把内参、安装、地图参数从命令行挪到 JSON，方便标定后改一次到处用。

实机上唯一需要动手填的是 `configs/duckvision.json` 里的三个数：
ToF 视场角（水平/垂直）、相机离地高度、以及可选的 yaw 安装偏角。
"""

from __future__ import annotations

import json
import os
from dataclasses import fields

DEFAULT = {
    "camera": {"rgb_w": 320, "rgb_h": 240, "fov_h_deg": 62.0},
    "tof": {"w": 100, "h": 100, "fov_h_deg": 62.0, "fov_v_deg": 48.3, "max_range_m": 6.0},
    "mount": {"height_m": 0.32, "yaw_offset_deg": 0.0, "pitch_offset_deg": 0.0},
    "map": {"bounds": [-1.0, -3.0, 7.0, 3.0], "res_m": 0.05, "voxel_m": 0.03},
    "pipeline": {"alpha_rot": 0.10, "zoom": 1.06, "cmd_speed": 0.0,
                 "prior_weight_t": 0.2, "prior_weight_r": 3.0},
}


def _merge(base: dict, over: dict) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path: str | None = None) -> dict:
    """读配置；缺项用默认值补齐。文件不存在直接报错（别静默用默认值跑实机）。"""
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT.items()}
    if path:
        if not os.path.exists(path):
            raise FileNotFoundError(f"配置文件不存在: {path}")
        with open(path, encoding="utf-8") as f:
            cfg = _merge(cfg, json.load(f))
    return cfg


def pipeline_kwargs(cfg: dict) -> dict:
    """把配置里跟 PipelineConfig 同名的项挑出来。"""
    names = {f.name for f in fields(PipelineConfigRef())}
    out = {}
    for k, v in cfg.get("pipeline", {}).items():
        if k in names:
            out[k] = v
    m = cfg.get("map", {})
    if "bounds" in m:
        out["bounds"] = tuple(m["bounds"])
    if "res_m" in m:
        out["map2d_res"] = m["res_m"]
    if "voxel_m" in m:
        out["voxel"] = m["voxel_m"]
    out.setdefault("camera_height", cfg.get("mount", {}).get("height_m", 0.32))
    out.setdefault("init_height", cfg.get("mount", {}).get("height_m", 0.32))
    return out


def PipelineConfigRef():
    """避免循环 import：只在需要字段名时拿一下类。"""
    from .pipeline import PipelineConfig
    return PipelineConfig


def write_template(path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(DEFAULT, f, ensure_ascii=False, indent=2)
    return path

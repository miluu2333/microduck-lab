"""Training entry point for the roller course (run through run_roller.sh).

    ROLLER_STAGE=angle ROLLER_VISION=0 ROLLER_RUN=smoke \
        python train_roller.py --env.scene.num-envs 64 --agent.max-iterations 5

`ROLLER_MODE=check` prints the resolved configuration without building the
simulator, which is the cheapest way to catch a broken config/import.
"""
from __future__ import annotations

import json
import os
import sys

import roller_course as rc


def settings() -> dict:
    arch = os.environ.get("ROLLER_ARCH", "heading_error").strip().lower() or "heading_error"
    return dict(stage=os.environ.get("ROLLER_STAGE", "angle"),
                vision=os.environ.get("ROLLER_VISION", "0") == "1",
                run=os.environ.get("ROLLER_RUN", "roller"),
                mode=os.environ.get("ROLLER_MODE", "train"),
                arch=arch)


def check() -> None:
    import roller_env

    s = settings()
    cfg = roller_env.make_cfg(False, s["stage"], s["vision"])
    arch_info = roller_env.arch_check_report(s["stage"], s["vision"])
    actuator = cfg.scene.entities["robot"].articulation.actuators[0]
    report = dict(
        task=roller_env.TASK,
        stage=s["stage"],
        mix=rc.stage_mix(s["stage"]),
        vision=s["vision"],
        arch=arch_info["arch"],
        wmax=arch_info["wmax"],
        pid=arch_info["pid"],
        inner_weights=arch_info["inner_weights"],
        obs_semantics=arch_info["obs_semantics"],
        episode_s=cfg.episode_length_s,
        physics_dt=cfg.sim.mujoco.timestep,
        decimation=cfg.decimation,
        action_scale=cfg.actions["joint_pos"].scale,
        rewards=sorted(cfg.rewards),
        commands=sorted(cfg.commands),
        curricula=sorted(cfg.curriculum),
        terminations=sorted(cfg.terminations),
        actuator=dict(json_path=str(actuator.json_path), kp_fw=actuator.kp_fw,
                      vin_range=tuple(actuator.vin_range), vin_min=actuator.vin_min,
                      delay=(actuator.delay_min_lag, actuator.delay_max_lag)),
        speed_map=rc.speed_map().describe(),
        vision_bridge=__import__("vision_bridge").describe(),
        hardware_approved=rc.course()["hardware_approved"],
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main() -> None:
    s = settings()
    if s["mode"] == "check":
        check()
        return
    import roller_env

    roller_env.register(s["stage"], s["vision"], s["run"])
    from mjlab.scripts.train import main as train_main

    sys.argv = ["train_roller.py",roller_env.TASK] + sys.argv[1:]
    train_main()


if __name__ == "__main__":
    main()

"""Per-environment PyTorch rewards for 50 Hz roller control. Manager scales by dt once."""
from dataclasses import dataclass
import math
import torch

# Positive magnitudes, signed weights. All angles rad. Distances m, speed m/s.
WEIGHTS = dict(upright=2., stand=2., progress=3., speed=1.5, heading=3.5,
               closing=1.2, crossing=-1.5, damping=-1., lateral=-.6,
               center=2., braking=2., reverse=-1., effort_delta=-.18,
               coast_distance=-1., fall=-20.)

@dataclass
class Batch:
    # Scalars: [N]. action_delta: [N,14]. Booleans: [N] torch.bool.
    up: torch.Tensor                  # trunk up dot world up
    vx: torch.Tensor                  # body frame, positive forward
    vy: torch.Tensor
    speed_ref: torch.Tensor           # nonnegative physical reference, NOT obs[48]
    error: torch.Tensor               # true wrapped target minus yaw (before observation clip)
    prev_error: torch.Tensor
    yaw_rate: torch.Tensor            # world z
    yaw_ref_rate: torch.Tensor        # smooth reference derivative, 0 on steps
    action_delta: torch.Tensor
    offset: torch.Tensor              # true cross-track error, not pixels
    coast_path: torch.Tensor          # planar distance accumulated from start of decel
    coast_budget: torch.Tensor        # fixed at onset, not updated from current speed
    brake: torch.Tensor               # true through the entire decel and stop hold
    track: torch.Tensor               # genuine path task, not a pure heading step
    discontinuity: torch.Tensor       # reset, reference step, vision reacquisition
    fallen: torch.Tensor              # actual failure, not timeout


def wrap(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


def twist(drive, error):
    return torch.stack((drive.clamp(0., .6), torch.zeros_like(drive),
                        wrap(error).clamp(-.5, .5)), dim=-1)


def quality(x, width):
    return 1. / (1. + (x / width).square())


def terms(b: Batch, dt=.02):
    if dt <= 0:
        raise ValueError('dt must be positive')
    moving = (b.speed_ref > .025) & ~b.brake
    idle = ~moving & ~b.brake
    ref = b.speed_ref.clamp_min(0.)
    err, prev = wrap(b.error), wrap(b.prev_error)
    planar = torch.sqrt(b.vx.square()+b.vy.square())
    upright = quality(1.-b.up.clamp(-1.,1.), .055)
    # Positive tracking credit for movement requires actual movement. Do not
    # multiply signed penalties by progress: wrong-way and stopped must not win.
    ratio = (b.vx / ref.clamp_min(.05)).clamp(-1.,1.)
    gating = torch.where(moving, ratio.relu(), torch.ones_like(ratio))
    near = quality(err, math.radians(6))
    yaw_residual = b.yaw_rate - b.yaw_ref_rate
    continuous = ~b.discontinuity & (prev.abs()<math.pi/2) & (err.abs()<math.pi/2)
    # No bonus for crossing zero at speed. Smooth reference feed-forward avoids
    # punishing a stable turn. Never finite-difference a changed step target.
    crossing = continuous & (prev*err<0.)
    signed_drop = ((prev.abs()-err.abs()) / dt).clamp(-2.,2.) / 2.
    cost_delta = b.action_delta.square().mean(-1)
    budget_excess = (b.coast_path-b.coast_budget).relu()
    r = dict(
        upright=upright,
        stand=idle * quality(planar,.025) * upright,
        progress=moving * ratio * torch.cos(err).clamp_min(0.),
        speed=moving * gating * quality(b.vx-ref,.08),
        heading=gating * quality(err,math.radians(10)),
        closing=continuous * signed_drop,
        crossing=crossing * (1.-quality(yaw_residual,.45)),
        damping=near * (1.-quality(yaw_residual,.5)),
        lateral=1.-quality(b.vy,.10),
        center=b.track * gating * quality(b.offset,.04),
        braking=b.brake * quality(planar-ref,.06),
        reverse=(1.-quality(b.vx.clamp_max(0.),.05)),
        effort_delta=(~b.discontinuity) * cost_delta/(cost_delta+.04),
        coast_distance=b.brake * (1.-quality(budget_excess,.05)),
        fall=b.fallen.to(b.vx.dtype),
    )
    return {k: torch.where(b.fallen, torch.zeros_like(v), v) if k!='fall' else v
            for k,v in r.items()}


def reward(b: Batch, dt=.02):
    # Terminal charge is an impulse, so compensate the manager's dt here only.
    return sum(WEIGHTS[k]*v/(dt if k=='fall' else 1.) for k,v in terms(b,dt).items())

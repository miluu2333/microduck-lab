"""6.3A candidate. Per-sample terms, before the simulator's single dt scaling."""
import torch


def rate_cost(actual, target, width):
    """Smooth saturating error, in rad/s. Does not reward spinning faster."""
    e2 = ((actual - target) / width).square()
    return e2 / (1.0 + e2)


def pivot_terms(twist, yaw, velocity_xy):
    """Only for commanded pivots, not moving arcs or squat/stand."""
    target = twist[:, 2]
    active = (target.abs() > .2) & (twist[:, :2].square().sum(-1) < .02**2)
    ratio = yaw * target.sign() / target.abs().clamp_min(.2)
    # Full progress at command speed; no plateau for overspeed. Keep a
    # signed signal even when the precision term is small.
    progress = ratio.clamp(-1., 1.) / (1. + (ratio - 1.).relu().square())
    accuracy = 1. - rate_cost(yaw, target, .45)
    drift = torch.exp(-velocity_xy.square().sum(-1) / .05**2)
    return active * progress, active * accuracy, active * progress.relu() * drift


def gait_quality(twist, velocity_b, yaw, contacts, foot_velocity_w, normal):
    """Reward forward tracking on supported feet, not foot motion in place."""
    speed = twist[:, 0]
    ratio = velocity_b[:, 0] / speed.clamp_min(.12)
    progress = ratio.clamp(0., 1.) / (1. + (ratio - 1.).relu().square())
    tangent = foot_velocity_w - (foot_velocity_w * normal[:, None]).sum(-1, keepdim=True) * normal[:, None]
    count = contacts.sum(-1)
    slip2 = (tangent.square().sum(-1) * contacts).sum(-1) / count.clamp_min(1)
    grip = (count > 0) / (1. + slip2 / .10**2)
    tracking = (1. - rate_cost(yaw, twist[:, 2], .50)) / (1. + (velocity_b[:, 1] / .12).square())
    return (speed > .09) * progress * grip * tracking


def heading_vector(q):
    """Horizontal projection of the forward axis, MuJoCo wxyz convention."""
    w, x, y, z = q.unbind(-1)
    v = torch.stack((1 - 2 * (y*y + z*z), 2 * (w*z + x*y)), dim=-1)
    return torch.nn.functional.normalize(v, dim=-1, eps=1e-6)


def imitation_cost(aux, target_pos, target_quat, yaw_world, target_yaw_world):
    # Penalize world heading before target re-anchoring. Chord error is
    # periodic and retains signal outside the upstream narrow Gaussian.
    delta = heading_vector(aux[:, 3:7]) - heading_vector(target_quat)
    heading = .5 * delta.square().sum(-1)
    offset = (aux[:, :2] - target_pos[:, :2]) / .12
    xy = offset.square().sum(-1)
    # Bound total deduction to 0.90/s; never force arc velocity to zero.
    return .30 * heading + .20 * xy / (1. + xy) + .10 * rate_cost(
        yaw_world, target_yaw_world, 1.2)

"""Bounded alignment helpers for the simulation-only endpoint experiment."""
import math

from brake_controller import stop
from corridor_policy import wrap

TURN_THRESHOLD=math.radians(16)
MAX_TURN=math.radians(33)
TURN_TICKS=160
TURN_TOLERANCE=.032


def plan(forward,left):
    """Convert the current body-relative tag estimate to a bounded turn."""
    if not all(map(math.isfinite,(forward,left))):
        return None
    if not .015<forward<.22 or abs(left)>.12:
        return None
    bearing=math.atan2(left,forward)
    if abs(bearing)>math.radians(65):
        return None
    return max(-MAX_TURN,min(MAX_TURN,bearing)) if abs(bearing)>TURN_THRESHOLD else 0.


def turn(body,amount,limit=TURN_TICKS,trace=None):
    """Pose-only command, simulated IMU attitude and bounded time; then brake."""
    start=body.sample()['heading']
    goal=wrap(start+amount)
    reason='timeout'
    ticks=0
    for _ in range(limit):
        error=wrap(goal-body.sample()['heading'])
        if trace is not None:trace.append([ticks,round(math.degrees(error),2)])
        if abs(error)<=TURN_TOLERANCE:
            reason='aligned'
            break
        command=math.copysign(min(.6,max(.3,1.8*abs(error))),error)
        s=body.tick('pose',0.,command)
        ticks+=1
        if s['up']<.90 or not .07<s['z']<.18:
            reason='unstable'
            break
    else:
        # Check the final permitted state too, without issuing another command.
        if abs(wrap(goal-body.sample()['heading']))<=TURN_TOLERANCE:
            reason='aligned'
    error_before_brake=wrap(goal-body.sample()['heading'])
    brake=stop(body,'baseline')
    change=wrap(body.sample()['heading']-start)
    return dict(result=reason,ticks=ticks,goal_deg=math.degrees(amount),
                error_before_brake_deg=math.degrees(error_before_brake),
                change_deg=math.degrees(change),brake=brake)

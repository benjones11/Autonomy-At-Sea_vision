"""
Helm safety guard for set_heading / set_speed.

Before this, the server applied whatever the LLM sent: NaN, a 180 degree
swing in one step, or a jump to full speed. This module checks every command:
  * rejects values that are not real numbers (NaN, inf, text)
  * limits how far the heading can change in one command (shortest way round)
  * limits how much the speed can change in one command
  * keeps speed between 0 and MAX_SPEED_KN
Every result says whether the command was limited and why, so the LLM can
send a follow-up command. Limits are in config.py and can be overridden with
the env vars MAX_TURN_PER_COMMAND_DEG, MAX_SPEED_CHANGE_KN, MAX_SPEED_KN.
"""

import math
import os

try:
    import config as _config
except Exception:
    _config = None

_DEFAULTS = {"MAX_TURN_PER_COMMAND_DEG": 45.0, "MAX_SPEED_CHANGE_KN": 3.0, "MAX_SPEED_KN": 15.0}


def limit(name):
    """Current value of a limit: env var, then config.py, then default."""
    env = os.environ.get(name)
    if env is not None:
        try:
            value = float(env)
            if math.isfinite(value) and value > 0:
                return value
        except ValueError:
            pass
    return float(getattr(_config, name, _DEFAULTS[name]))


def _as_number(value):
    """Return value as a finite float, or None if it isn't one."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def signed_turn(old_heading, new_heading):
    """Shortest turn from old to new in degrees. + is starboard, - is port."""
    return (new_heading - old_heading + 180.0) % 360.0 - 180.0


def guard_heading(old_heading, requested):
    """Return ok, heading (to apply), requested, limited, reason."""
    number = _as_number(requested)
    if number is None:
        return {"ok": False, "heading": old_heading, "requested": requested, "limited": False,
                "reason": f"Rejected: heading {requested!r} is not a valid number. Heading unchanged."}
    target = number % 360.0
    turn = signed_turn(old_heading, target)
    max_turn = limit("MAX_TURN_PER_COMMAND_DEG")
    if abs(turn) <= max_turn:
        return {"ok": True, "heading": target, "requested": number, "limited": False, "reason": None}
    heading = (old_heading + math.copysign(max_turn, turn)) % 360.0
    side = "starboard" if turn > 0 else "port"
    return {"ok": True, "heading": heading, "requested": number, "limited": True,
            "reason": (f"Limited: a {abs(turn):.0f} deg turn to {side} was requested; "
                       f"turned {max_turn:.0f} deg (max per command). "
                       f"Send set_heading({target:.0f}) again to continue the turn.")}


def guard_speed(old_speed, requested):
    """Return ok, speed (to apply), requested, limited, reason."""
    number = _as_number(requested)
    if number is None:
        return {"ok": False, "speed": old_speed, "requested": requested, "limited": False,
                "reason": f"Rejected: speed {requested!r} is not a valid number. Speed unchanged."}
    max_speed = limit("MAX_SPEED_KN")
    max_change = limit("MAX_SPEED_CHANGE_KN")
    reasons = []
    target = number
    if target < 0:
        target = 0.0
        reasons.append(f"{number:g} kn is below 0; using 0 kn")
    elif target > max_speed:
        target = max_speed
        reasons.append(f"{number:g} kn is above the {max_speed:g} kn maximum; using {max_speed:g} kn")
    speed = target
    if abs(target - old_speed) > max_change:
        speed = old_speed + math.copysign(max_change, target - old_speed)
        reasons.append(f"changed by {max_change:g} kn (max per command); "
                       f"send set_speed({target:g}) again to continue")
    return {"ok": True, "speed": round(speed, 3), "requested": number, "limited": bool(reasons),
            "reason": ("Limited: " + "; ".join(reasons) + ".") if reasons else None}

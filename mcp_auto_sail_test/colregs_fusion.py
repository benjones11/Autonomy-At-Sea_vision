"""
COLREGS fusion: combine YOLO vessel classifications with the segmentation
hazard signal before telling the AI Captain what to do.

Why this exists
---------------
check_colregs_situation() used to build its summary from YOLO detections
alone. When YOLO found nothing, the summary was "No vessels detected.
Maintain course and speed." even if U-Net segmentation had just reported
DANGER with an obstacle a few feet away. The Captain received both
messages and repeated both (seen in the Test 5 dashboard run).

This module is pure Python (no torch / ultralytics) so it can be unit
tested anywhere. Rules applied:

1. A hazard from ANY source means the summary never says "maintain course".
2. "Non Vessel Object" detections (buoys, debris, rocks) are obstacles, not
   vessels, so they get collision-avoidance guidance (Rules 6-8), not the
   head-on / crossing rules (13-15).
3. "Unknown" vessels are treated cautiously: no stand-on advice.
4. When a YOLO classification exists, its COLREGS rule is kept and reported.
"""
from typing import Any, Callable, Dict, List, Optional

NON_VESSEL_TYPES = {"Non Vessel Object"}
UNKNOWN_TYPES = {"Unknown"}
HAZARD_ACTIONS = {"GIVE_WAY", "ALTER_STARBOARD", "AVOID_OBSTACLE", "CAUTION"}

# Segmentation says DANGER, or the closest obstacle is nearer than this.
DEFAULT_DANGER_FT = 20.0

OBSTACLE_RULE = ("Rules 6-8 - Obstacle, not a vessel: safe speed, assess risk "
                 "of collision, take early action to avoid")
UNKNOWN_RULE = ("Rules 7-8 - Vessel type unknown: assume risk of collision, "
                "do not stand on, keep well clear")


def classify_detection(det: Dict[str, Any],
                       vessel_rule_fn: Callable[[str, float], Dict[str, Any]]) -> Dict[str, Any]:
    """Return the recommended action for one detection.

    vessel_rule_fn is yolo_detection.get_colregs_action (passed in so this
    module stays free of model imports).
    """
    vtype = det.get("vessel_type", "Unknown")
    bearing = float(det.get("estimated_bearing_deg", 0.0))
    if vtype in NON_VESSEL_TYPES:
        return {"vessel_type": vtype, "relative_bearing": bearing, "situation": "OBSTACLE",
                "action": "AVOID_OBSTACLE", "rule": OBSTACLE_RULE}
    if vtype in UNKNOWN_TYPES:
        return {"vessel_type": vtype, "relative_bearing": bearing, "situation": "UNKNOWN",
                "action": "CAUTION", "rule": UNKNOWN_RULE}
    return vessel_rule_fn(vtype, bearing)


def segmentation_hazard(segmentation: Optional[Dict[str, Any]],
                        danger_ft: float = DEFAULT_DANGER_FT) -> Optional[str]:
    """Return a short hazard description if segmentation reports danger."""
    if not segmentation:
        return None
    # vision.py reports e.g. "DANGER - Obstacle very close" / "CAUTION - Limited clearance"
    nav = str(segmentation.get("navigability", "")).split(" - ")[0].strip().upper()
    closest = segmentation.get("closest_obstacle_ft")
    if closest is None:
        closest = (segmentation.get("summary") or {}).get("min_distance_ft")
    if closest is None:
        obs = segmentation.get("closest_obstacles") or []
        if isinstance(obs, list) and obs and isinstance(obs[0], dict):
            closest = obs[0].get("distance_ft")
    if nav == "DANGER" or (closest is not None and float(closest) < danger_ft):
        where = f", closest obstacle {float(closest):.1f} ft" if closest is not None else ""
        return f"Segmentation: {nav or 'obstacle'}{where}"
    return None


def fuse(detections: List[Dict[str, Any]],
         segmentation: Optional[Dict[str, Any]],
         vessel_rule_fn: Callable[[str, float], Dict[str, Any]],
         danger_ft: float = DEFAULT_DANGER_FT) -> Dict[str, Any]:
    """Combine per-detection COLREGS actions with the segmentation signal."""
    actions = [classify_detection(d, vessel_rule_fn) | {"confidence": d.get("confidence")}
               for d in detections]
    hazards = [f"{a['vessel_type']} at {a['relative_bearing']:+.0f} deg: {a['action']}"
               for a in actions if a["action"] in HAZARD_ACTIONS]
    seg = segmentation_hazard(segmentation, danger_ft)
    if seg:
        hazards.append(seg)

    if not hazards:
        if actions:
            msg = "STAND ON - no vessel requires us to give way. Maintain course and speed (Rule 17)."
            overall = "STAND_ON"
        else:
            msg = "No hazards from YOLO or segmentation. Maintain course and speed; keep a lookout (Rule 5)."
            overall = "MAINTAIN"
        return {"overall_action": overall, "action_required": False, "risk_level": "low",
                "summary": msg, "hazard_sources": [], "actions": actions}

    give_way = [a for a in actions if a["action"] in ("GIVE_WAY", "ALTER_STARBOARD")]
    if give_way:
        a = give_way[0]
        overall = a["action"]
        msg = f"{a['action'].replace('_', ' ')} - {a['rule']}."
        if seg:
            msg += f" Also: {seg}."
    elif any(a["action"] == "AVOID_OBSTACLE" for a in actions) or seg:
        overall = "SLOW_AND_AVOID"
        what = (f"{seg}." if seg and not any(a["action"] == "AVOID_OBSTACLE" for a in actions)
                else "Obstacle detected (not a vessel).")
        msg = (f"{what} Reduce speed and alter course away from it; do not stand on "
               "(Rules 6, 7, 8).")
    else:
        overall = "CAUTION"
        msg = "Unidentified vessel. Assume risk of collision and keep well clear (Rules 7, 8)."

    high = any((a.get("confidence") or 0) > 0.7 for a in actions if a["action"] in HAZARD_ACTIONS) or bool(seg)
    return {"overall_action": overall, "action_required": True,
            "risk_level": "high" if high else "medium",
            "summary": msg, "hazard_sources": hazards, "actions": actions}

"""Unit tests for colregs_fusion (runs without a GPU, torch or model weights).

    cd mcp_auto_sail_test && python -m pytest tests/test_colregs_fusion.py -v
"""
import sys
import types
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
# yolo_detection imports torch at module level; the rule functions don't use it.
sys.modules.setdefault("torch", types.ModuleType("torch"))

import colregs_fusion as cf  # noqa: E402
from yolo_detection import get_colregs_action, _generate_colregs_summary, VESSEL_CLASSES, COLREGS_PRIORITY  # noqa: E402

# Values from the Test 5 dashboard run (boat.jpeg)
TEST5_SEG = {"navigability": "DANGER - Obstacle very close",
             "summary": {"min_distance_ft": 6.3}}
SAFE_SEG = {"navigability": "SAFE - Clear water ahead",
            "summary": {"min_distance_ft": 180.0}}


def det(vtype, bearing, conf=0.9):
    return {"vessel_type": vtype, "estimated_bearing_deg": bearing, "confidence": conf}


# --- the Captain bug -------------------------------------------------------

def test_old_logic_reproduces_captain_bug():
    """Before the fix: empty YOLO list -> 'maintain course' despite DANGER."""
    old = _generate_colregs_summary([])
    assert "Maintain course and speed" in old["message"]
    assert old["action_required"] is False


def test_danger_with_no_yolo_detections_is_not_maintain_course():
    out = cf.fuse([], TEST5_SEG, get_colregs_action)
    assert out["action_required"] is True
    assert out["overall_action"] == "SLOW_AND_AVOID"
    assert "maintain course" not in out["summary"].lower()
    assert any("6.3 ft" in h for h in out["hazard_sources"])
    assert out["risk_level"] == "high"


def test_all_clear_still_says_maintain():
    out = cf.fuse([], SAFE_SEG, get_colregs_action)
    assert out["action_required"] is False
    assert out["overall_action"] == "MAINTAIN"


def test_close_obstacle_counts_even_without_danger_label():
    seg = {"navigability": "CAUTION - Limited clearance", "summary": {"min_distance_ft": 12.0}}
    out = cf.fuse([], seg, get_colregs_action)
    assert out["action_required"] is True


def test_missing_segmentation_falls_back_to_yolo_only():
    out = cf.fuse([det("Power Driven Vessel", -40)], None, get_colregs_action)
    assert out["overall_action"] == "STAND_ON"


# --- non-vessel objects ----------------------------------------------------

def test_old_logic_treats_buoy_as_head_on_vessel():
    assert get_colregs_action("Non Vessel Object", 0)["situation"] == "HEAD_ON"


def test_buoy_dead_ahead_is_obstacle_not_rule_14():
    out = cf.fuse([det("Non Vessel Object", 0)], SAFE_SEG, get_colregs_action)
    a = out["actions"][0]
    assert a["action"] == "AVOID_OBSTACLE"
    assert "Rule 14" not in a["rule"]
    assert out["action_required"] is True


def test_buoy_to_starboard_is_not_rule_15_give_way():
    a = cf.classify_detection(det("Non Vessel Object", 20), get_colregs_action)
    assert a["action"] == "AVOID_OBSTACLE"
    assert "Rule 15" not in a["rule"]


# --- vessel rules are preserved -----------------------------------------------

def test_sailing_vessel_still_gets_rule_18_give_way():
    out = cf.fuse([det("Sailing Vessel", 10)], SAFE_SEG, get_colregs_action)
    assert out["overall_action"] == "GIVE_WAY"
    assert "Rule 18" in out["summary"]


def test_power_vessel_from_port_stand_on():
    out = cf.fuse([det("Power Driven Vessel", -30)], SAFE_SEG, get_colregs_action)
    assert out["overall_action"] == "STAND_ON"
    assert out["action_required"] is False


def test_stand_on_overridden_when_segmentation_reports_danger():
    out = cf.fuse([det("Power Driven Vessel", -30)], TEST5_SEG, get_colregs_action)
    assert out["action_required"] is True
    assert "maintain course" not in out["summary"].lower()


def test_unknown_vessel_never_gets_stand_on():
    out = cf.fuse([det("Unknown", -30)], SAFE_SEG, get_colregs_action)
    assert out["overall_action"] == "CAUTION"
    assert out["action_required"] is True


def test_give_way_mentions_segmentation_too():
    out = cf.fuse([det("Sailing Vessel", 10)], TEST5_SEG, get_colregs_action)
    assert out["overall_action"] == "GIVE_WAY"
    assert "Segmentation" in out["summary"]


def test_every_model_class_has_a_priority_and_a_decision():
    """Guards against name typos between VESSEL_CLASSES and COLREGS_PRIORITY."""
    for name in VESSEL_CLASSES.values():
        assert name in COLREGS_PRIORITY, name
        for bearing in (-40, -5, 0, 5, 40):
            out = cf.fuse([det(name, bearing)], SAFE_SEG, get_colregs_action)
            assert out["overall_action"] in {"GIVE_WAY", "ALTER_STARBOARD", "STAND_ON",
                                             "SLOW_AND_AVOID", "CAUTION"}, (name, bearing)

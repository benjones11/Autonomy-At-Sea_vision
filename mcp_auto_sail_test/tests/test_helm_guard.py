"""Tests for helm_guard.py and the guarded set_heading / set_speed tools.

Run from mcp_auto_sail_test:  python -m pytest tests/test_helm_guard.py -v
"""
import ast
import math
import os
import sys

import pytest

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, SRC)

import helm_guard as hg  # noqa: E402


@pytest.fixture(autouse=True)
def clear_env(monkeypatch):
    for name in ("MAX_TURN_PER_COMMAND_DEG", "MAX_SPEED_CHANGE_KN", "MAX_SPEED_KN"):
        monkeypatch.delenv(name, raising=False)


def _tools():
    """Load the real set_heading / set_speed from mcp_server.py without MCP or torch."""
    tree = ast.parse(open(os.path.join(SRC, "mcp_server.py"), encoding="utf-8").read())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("set_heading", "set_speed")]
    for fn in fns:
        fn.decorator_list = []
    state = {"heading": 45.0, "speed": 5.0}
    g = {"vessel_state": state, "guard_heading": hg.guard_heading,
         "guard_speed": hg.guard_speed, "signed_turn": hg.signed_turn}
    exec(compile(ast.Module(body=fns, type_ignores=[]), "mcp_server.py", "exec"), g)
    return g["set_heading"], g["set_speed"], state


@pytest.mark.parametrize("old,new,expected", [
    (45, 90, 45), (90, 45, -45), (350, 10, 20), (10, 350, -20), (0, 180, -180), (45, 45, 0),
])
def test_signed_turn_takes_short_way(old, new, expected):
    assert hg.signed_turn(old, new) == pytest.approx(expected)


def test_small_turn_applied_in_full():
    r = hg.guard_heading(45, 80)
    assert r["ok"] and not r["limited"] and r["heading"] == 80


def test_large_turn_limited_to_max():
    r = hg.guard_heading(45, 225)
    assert r["limited"] and abs(hg.signed_turn(45, r["heading"])) == pytest.approx(45)
    assert "set_heading(225)" in r["reason"]


def test_turn_across_north_goes_short_way():
    assert hg.guard_heading(350, 100)["heading"] == pytest.approx(35)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "north", None, True])
def test_invalid_heading_rejected(bad):
    r = hg.guard_heading(45, bad)
    assert not r["ok"] and r["heading"] == 45 and "Rejected" in r["reason"]


def test_heading_over_360_wraps():
    r = hg.guard_heading(45, 405)
    assert r["heading"] == pytest.approx(45) and not r["limited"]


def test_small_speed_change_applied():
    r = hg.guard_speed(5, 7)
    assert r["speed"] == 7 and not r["limited"]


def test_big_speed_jump_limited():
    r = hg.guard_speed(5, 15)
    assert r["speed"] == 8 and r["limited"]


def test_negative_speed_reported_not_silent():
    r = hg.guard_speed(2, -4)
    assert r["speed"] == 0 and r["limited"] and "below 0" in r["reason"]


def test_over_max_speed_capped():
    r = hg.guard_speed(14, 40)
    assert r["speed"] == 15 and "above the 15" in r["reason"]


@pytest.mark.parametrize("bad", [float("nan"), float("-inf"), "fast"])
def test_invalid_speed_rejected(bad):
    r = hg.guard_speed(5, bad)
    assert not r["ok"] and r["speed"] == 5


def test_env_var_overrides_limits(monkeypatch):
    monkeypatch.setenv("MAX_TURN_PER_COMMAND_DEG", "90")
    monkeypatch.setenv("MAX_SPEED_CHANGE_KN", "10")
    assert hg.guard_heading(0, 80)["limited"] is False
    assert hg.guard_speed(5, 15)["speed"] == 15


def test_bad_env_var_falls_back(monkeypatch):
    monkeypatch.setenv("MAX_TURN_PER_COMMAND_DEG", "banana")
    assert hg.limit("MAX_TURN_PER_COMMAND_DEG") == 45.0


def test_tool_set_heading_nan_leaves_heading():
    set_heading, _, state = _tools()
    r = set_heading(float("nan"))
    assert r["status"] == "rejected" and state["heading"] == 45 and not math.isnan(state["heading"])


def test_tool_set_heading_limited_then_completes():
    set_heading, _, state = _tools()
    assert set_heading(225)["status"] == "limited"
    for _ in range(5):
        if set_heading(225)["status"] == "success":
            break
    assert state["heading"] == pytest.approx(225)


def test_tool_set_speed_ramps():
    _, set_speed, state = _tools()
    seen = [set_speed(15)["new_speed"] for _ in range(5)]
    assert seen == [8, 11, 14, 15, 15] and state["speed"] == 15

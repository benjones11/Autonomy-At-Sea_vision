"""Unit tests for stale-data detection (requirement SN-P3). No models needed.

    cd mcp_auto_sail_test && python -m pytest tests/test_freshness.py -v
"""
import inspect
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import freshness as fr  # noqa: E402

NOW = datetime(2026, 12, 18, 18, 0, 0)


def ts(seconds_ago):
    return (NOW - timedelta(seconds=seconds_ago)).isoformat()


def test_default_limit_is_two_seconds(monkeypatch):
    monkeypatch.delenv("MAX_DATA_AGE_S", raising=False)
    assert fr.stale_limit() == 2.0


def test_fresh_capture_is_not_stale():
    out = fr.annotate({"summary": "GIVE WAY"}, ts(1), now=NOW, limit=2)
    assert out["stale"] is False
    assert out["data_age_s"] == 1.0
    assert out["summary"] == "GIVE WAY"          # untouched
    assert "stale_warning" not in out


def test_old_capture_is_stale_and_summary_warns():
    out = fr.annotate({"summary": "No vessels detected. Maintain course and speed."},
                      ts(45), now=NOW, limit=2)
    assert out["stale"] is True
    assert out["data_age_s"] == 45.0
    assert out["summary"].startswith("[STALE DATA")
    assert "45 s old" in out["summary"]
    assert "analyze_environment()" in out["stale_warning"]


def test_exactly_at_limit_is_not_stale():
    assert fr.annotate({}, ts(2), now=NOW, limit=2)["stale"] is False


def test_message_field_also_gets_warning():
    out = fr.annotate({"message": "Clear water ahead"}, ts(30), now=NOW, limit=2)
    assert out["message"].startswith("[STALE DATA")


def test_missing_or_bad_timestamp_counts_as_stale():
    for bad in (None, "", "not-a-time"):
        out = fr.annotate({"summary": "x"}, bad, now=NOW, limit=2)
        assert out["stale"] is True and out["data_age_s"] is None
        assert "unknown age" in out["stale_warning"]


def test_original_result_is_not_modified():
    original = {"summary": "Maintain course"}
    fr.annotate(original, ts(60), now=NOW, limit=2)
    assert original == {"summary": "Maintain course"}


def test_non_dict_results_pass_through():
    assert fr.annotate(["a", "b"], ts(60), now=NOW) == ["a", "b"]


def test_env_variable_overrides_limit(monkeypatch):
    monkeypatch.setenv("MAX_DATA_AGE_S", "10")
    assert fr.stale_limit() == 10.0
    monkeypatch.setenv("MAX_DATA_AGE_S", "oops")
    assert fr.stale_limit() == fr._CONFIG_LIMIT


def test_decorator_adds_freshness_and_keeps_tool_identity():
    status = {"status": "segmented", "timestamp": (datetime.now() - timedelta(seconds=30)).isoformat()}

    @fr.report_freshness(lambda: status)
    def check_water_ahead(distance_meters: float = 50.0) -> dict:
        """Quick check if there is navigable water ahead."""
        return {"message": "Clear water ahead", "distance_m": distance_meters}

    out = check_water_ahead(25.0)
    assert out["stale"] is True and out["distance_m"] == 25.0
    # MCP builds the tool schema from these, so they must survive the wrapper
    assert check_water_ahead.__name__ == "check_water_ahead"
    assert "navigable water" in check_water_ahead.__doc__
    assert list(inspect.signature(check_water_ahead).parameters) == ["distance_meters"]


def test_decorator_skips_when_nothing_captured():
    @fr.report_freshness(lambda: {"status": "no_capture"})
    def tool():
        return {"status": "no_capture", "recommendation": "Run analyze_environment()"}

    assert "stale" not in tool()


def test_mcp_server_wraps_the_three_capture_tools():
    src = (Path(__file__).resolve().parents[1] / "src" / "mcp_server.py").read_text(encoding="utf-8")
    for name in ("check_for_obstacles", "check_water_ahead", "check_colregs_situation"):
        assert f"@report_freshness(get_current_capture_status)\ndef {name}(" in src, name

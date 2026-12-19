"""
Stale-data detection for tools that reuse the last captured image
(requirement SN-P3: results older than 2 seconds must be marked stale).

check_for_obstacles(), check_water_ahead() and check_colregs_situation()
all answer from the most recent capture. Before this module they gave no
sign of how old that capture was, so advice based on an image taken a
minute ago looked exactly like advice based on one taken just now.

@report_freshness wraps those tools and adds to every result:
    data_age_s   seconds since the capture
    stale        True when older than STALE_AFTER_SECONDS (or age unknown)
and, when stale, a stale_warning plus a warning in front of "summary" /
"message" so the AI Captain repeats it to the operator.

Pure Python: unit-testable without the models.
"""
import functools
import os
from datetime import datetime
from typing import Any, Callable, Dict, Optional

try:  # default lives in config.py; MAX_DATA_AGE_S env var overrides it
    from config import STALE_AFTER_SECONDS as _CONFIG_LIMIT
except Exception:  # config missing or older version
    _CONFIG_LIMIT = 2.0


def stale_limit() -> float:
    """Seconds after which capture data counts as stale."""
    try:
        return float(os.environ.get("MAX_DATA_AGE_S", _CONFIG_LIMIT))
    except ValueError:
        return float(_CONFIG_LIMIT)


def capture_age_s(timestamp: Optional[str], now: Optional[datetime] = None) -> Optional[float]:
    """Age in seconds of an ISO timestamp (as written by vision.capture_image)."""
    if not timestamp:
        return None
    try:
        taken = datetime.fromisoformat(str(timestamp))
    except ValueError:
        return None
    now = now or datetime.now(taken.tzinfo)
    return max(0.0, (now - taken).total_seconds())


def annotate(result: Any, timestamp: Optional[str], now: Optional[datetime] = None,
             limit: Optional[float] = None) -> Any:
    """Add data_age_s / stale (and a warning when stale) to a tool result."""
    if not isinstance(result, dict):
        return result
    limit = stale_limit() if limit is None else limit
    age = capture_age_s(timestamp, now)
    stale = age is None or age > limit
    out = dict(result)
    out["data_age_s"] = None if age is None else round(age, 1)
    out["stale"] = stale
    if stale:
        how_old = "of unknown age" if age is None else f"{age:.0f} s old"
        warning = (f"STALE DATA: this is based on an image {how_old} (limit {limit:g} s). "
                   "Run analyze_environment() for a fresh capture before acting on it.")
        out["stale_warning"] = warning
        for key in ("summary", "message"):
            if isinstance(out.get(key), str) and out[key]:
                out[key] = f"[{warning}] {out[key]}"
    return out


def report_freshness(status_fn: Callable[[], Dict[str, Any]]):
    """Decorator factory: annotate a tool's result with the capture's age.

    status_fn is vision.get_current_capture_status. Tools that return early
    because nothing has been captured are passed through unchanged.
    """
    def decorator(tool):
        @functools.wraps(tool)  # keeps the name, docstring and signature MCP reads
        def wrapper(*args, **kwargs):
            result = tool(*args, **kwargs)
            status = status_fn() or {}
            if status.get("status") in (None, "no_capture"):
                return result
            return annotate(result, status.get("timestamp"))
        return wrapper
    return decorator

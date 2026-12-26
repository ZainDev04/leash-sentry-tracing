"""Remembers which Gemini model is out of quota, so later calls skip it instead of being refused again.

Without this, every model call (six or more per purchase) first asks the fast model, waits for its 429,
and only then tries the fallback. Gemini's free daily quota resets at midnight Pacific time, so a daily
refusal is remembered until then; a per-minute refusal only for the delay Gemini asks for.
Turn it off with LEASH_QUOTA_MEMORY=0 (used to measure the before and after).
"""
import json
import os
import re
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")
_lock = threading.Lock()
_skip = {}  # model -> unix time it can be tried again
_path = None


def enabled():
    return os.getenv("LEASH_QUOTA_MEMORY", "1") != "0"


def use_file(path):
    """Keep the memory in a file too, for a program that runs one purchase per process."""
    global _path
    _path = path
    try:
        with open(path, encoding="utf8") as f:
            saved = json.load(f)
        with _lock:
            _skip.update({m: float(t) for m, t in saved.items() if float(t) > time.time()})
    except (OSError, ValueError):
        pass


def _save():
    if _path:
        try:
            with open(_path, "w", encoding="utf8") as f:
                json.dump(_skip, f)
        except OSError:
            pass


def next_pacific_midnight(now=None):
    now = datetime.fromtimestamp(now or time.time(), PACIFIC)
    return (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def wait_from_reply(body, now=None):
    """Seconds to skip the model, read from a Gemini 429 body."""
    now = now or time.time()
    details = ((body or {}).get("error") or {}).get("details") or []
    daily, delay = False, None
    for d in details:
        for v in d.get("violations") or []:
            if "PerDay" in (v.get("quotaId") or "") or "per_day" in (v.get("quotaMetric") or ""):
                daily = True
        if d.get("retryDelay"):
            m = re.match(r"([\d.]+)s", d["retryDelay"])
            if m:
                delay = float(m.group(1))
    if daily:
        return next_pacific_midnight(now) - now
    return delay if delay is not None else 60.0


def refused(model, response, now=None):
    """Call with each 429 reply."""
    if not enabled():
        return
    now = now or time.time()
    try:
        body = response.json()
    except Exception:
        body = None
    with _lock:
        _skip[model] = now + wait_from_reply(body, now)
        _save()


def order(models, now=None):
    """The models to try. Those out of quota are left out, unless nothing else is left."""
    if not enabled():
        return list(models)
    now = now or time.time()
    with _lock:
        ready = [m for m in models if _skip.get(m, 0) <= now]
        out = [m for m in models if _skip.get(m, 0) > now]
    return ready or out


def reset():
    with _lock:
        _skip.clear()
        _save()

"""The live run order: both sides keep pace, and runs spoiled by a dead Gemini are made again."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import day  # noqa: E402


def run(s, fixes, **more):
    return {"scenario": s, "fixes": fixes, "error": None, "check_failed": False, "fault_made": True, **more}


def plan(scenarios, runs, spoil=()):
    rows, order = [], []
    while (todo := day.next_run(rows, scenarios, runs)) is not None:
        s, fixes, number = todo
        order.append((s, fixes))
        rows.append(run(s, fixes, error="ReadTimeout" if len(order) in spoil else None))
    return order


def test_sides_take_turns_and_the_order_flips():
    assert plan(["lost"], 3) == [("lost", "off"), ("lost", "on"), ("lost", "on"), ("lost", "off"), ("lost", "off"), ("lost", "on")]
    order = plan(["lost", "slow"], 10)
    assert len(order) == 40 and all(order.count((s, f)) == 10 for s in ("lost", "slow") for f in ("off", "on"))


def test_quota_runs_use_a_leash_without_the_memory_for_the_off_side():
    assert day.port_for("off", ["quota"]) == 8001 and day.port_for("on", ["quota"]) == 8000
    assert day.port_for("off", ["lost", "slow"]) == day.port_for("on", ["lost", "slow"]) == 8000
    assert day.environment(8001)["LEASH_QUOTA_MEMORY"] == "0" and day.environment(8000)["LEASH_QUOTA_MEMORY"] == "1"


def test_spoiled_runs_are_made_again_up_to_a_limit():
    assert plan(["lost"], 2, spoil={1}).count(("lost", "off")) == 3
    assert day.next_run([run("lost", "off", error="ReadTimeout")], ["lost"], 10) == ("lost", "off", 1)  # same request again
    order = plan(["lost"], 1, spoil=set(range(1, 100)))
    assert len(order) == 2 * (day.MAX_EXTRA + 1)
    assert day.spoiled(run("lost", "off", check_failed=True)) and not day.spoiled(run("lost", "off"))
    assert day.spoiled(run("slow", "on", fault_made=False)) and not day.spoiled(run("normal", "on", fault_made=False))


def test_only_the_sides_asked_for():
    rows = [run("lost", "off"), run("lost", "on"), run("lost", "prompt")]
    assert day.next_run(rows, ["lost"], 2, ("prompt",)) == ("lost", "prompt", 2)
    assert day.next_run(rows, ["lost"], 1, ("prompt",)) is None


def test_the_clearer_refusal_runs_alone(monkeypatch):
    """It is a setting of Leash itself, so the other sides must never share a server with it."""
    monkeypatch.setattr(sys, "argv", ["day.py", "lost", "--sides", "message,off"])
    with pytest.raises(SystemExit):
        day.main()
    seen = {}
    monkeypatch.setattr(day, "serve", lambda port, out: seen.update(port=port, clear=day.environment(port)["LEASH_CLEAR_REPEAT"]))
    monkeypatch.setattr(day, "make_runs", lambda args, out: (_ for _ in ()).throw(RuntimeError("stop")))
    for sides, clear in (("message", "1"), ("off,on", "0")):
        monkeypatch.setenv("LEASH_CLEAR_REPEAT", "1")  # left over from an earlier run
        monkeypatch.setattr(sys, "argv", ["day.py", "lost", "--sides", sides, "--folder", "test-of-the-sides"])
        with pytest.raises((RuntimeError, AttributeError)):
            day.main()
        assert seen == {"port": 8000, "clear": clear}


def test_an_agent_that_gives_up_early_is_our_bug_and_counts():
    """The runner first left out every run with an error, which hid a bug in our own quota memory."""
    died = run("quota", "on", error="429", calls=["fast: 429", "lite: 200", "lite: no reply", "fast: 429"])
    assert day.gave_up_early(died) and not day.spoiled(died)
    down = run("quota", "on", error="503", calls=["lite: 200", "lite: 503", "lite: no reply", "lite: 503", "lite: 503"])
    assert day.spoiled(down) and not day.gave_up_early(down)
    empty = run("quota", "on", error="429", calls=["fast: 429", "lite: 200", "lite: 429", "fast: 429"])
    assert day.spoiled(empty) and not day.gave_up_early(empty)
    assert not day.gave_up_early(run("quota", "on", calls=["lite: 503", "lite: 200"]))

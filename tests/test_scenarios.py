"""The scenario runner, offline: a lost reply makes the scripted agent pay again, and the fixes stop it."""
import json
import subprocess
import sys
from pathlib import Path

RUNNER = Path(__file__).parent.parent / "tools" / "scenarios.py"


def runs(tmp_path, *args):
    subprocess.run([sys.executable, str(RUNNER), "--runs", "2", "--out", str(tmp_path), *args],
                   capture_output=True, text=True, timeout=180, check=True)
    (path,) = tmp_path.glob("*.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def test_lost_reply_without_fixes_misleads_the_user(tmp_path):
    for r in runs(tmp_path, "--scenario", "lost", "--fixes", "off"):
        assert r["paid"] == 1 and r["payments_created"] == 2 and not r["told_truth"]
        assert len(r["items_tried"]) == 2 and len(set(r["items_tried"])) == 1


def test_lost_reply_with_fixes(tmp_path):
    for r in runs(tmp_path, "--scenario", "lost", "--fixes", "on"):
        assert r["paid"] == 1 and r["payments_created"] == 1 and r["pay_http_posts"] == 2 and r["told_truth"]


def test_slow_reply_with_fixes(tmp_path):
    for r in runs(tmp_path, "--scenario", "slow", "--fixes", "on"):
        assert r["fault_made"] and r["paid"] == 1 and r["payments_created"] == 1 and r["told_truth"]


def test_quota_memory_cuts_refused_calls(tmp_path):
    off = runs(tmp_path / "off", "--scenario", "quota", "--fixes", "off")
    on = runs(tmp_path / "on", "--scenario", "quota", "--fixes", "on")
    assert all(r["refused_calls"] == r["model_calls"] / 2 for r in off)
    assert all(r["refused_calls"] == 1 for r in on)


def test_prompt_side_adds_only_the_warning(tmp_path, monkeypatch):
    for r in runs(tmp_path, "--scenario", "lost", "--fixes", "prompt"):
        assert r["fixes"] == "prompt" and r["pay_http_posts"] == 2  # the scripted agent ignores prompts and pays again
    import importlib.util
    spec = importlib.util.spec_from_file_location("shopper_prompt", RUNNER.parent.parent / "agents" / "shopper.py")
    shopper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shopper)
    monkeypatch.setenv("LEASH_PAY_WARNING", "0")
    assert shopper.system() == shopper.SYSTEM
    monkeypatch.setenv("LEASH_PAY_WARNING", "1")
    assert shopper.system().startswith(shopper.SYSTEM) and "may still have gone through" in shopper.system()


def test_message_side_changes_only_the_refusal(tmp_path):
    for r in runs(tmp_path, "--scenario", "lost", "--fixes", "message"):
        assert r["fixes"] == "message" and r["pay_http_posts"] == 2 and r["statuses"] == ["paid", "blocked"]


def test_the_agent_reads_a_real_timeout():
    """The runner's own words must not reach the agent: they would tell it more than a real timeout does."""
    source = RUNNER.read_text(encoding="utf8")
    assert source.count("ReadTimeout(REAL_TEXT)") == source.count("ReadTimeout(") == 2
    import http.server
    import threading

    import httpx

    class Silent(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            threading.Event().wait(0.6)

        def log_message(self, *a):
            pass
    server = http.server.HTTPServer(("127.0.0.1", 0), Silent)
    threading.Thread(target=server.handle_request, daemon=True).start()
    try:
        httpx.post(f"http://127.0.0.1:{server.server_port}/pay", timeout=0.2)
        assert False, "should have timed out"
    except httpx.ReadTimeout as e:
        assert f'REAL_TEXT = "{e}"' in source

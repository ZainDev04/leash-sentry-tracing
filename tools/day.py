"""Makes the live runs one purchase at a time, with the fixes off and on in turn.

Run n uses shopping request n (scenarios.py has ten), so every request is run once with and once without the fixes.
Taking turns matters because Gemini has slow and busy hours: ten runs without the fixes followed by ten
with them would mix that up with the effect of the fixes. The order flips every round (off on, on off).

  python tools/day.py lost slow --runs 10          (starts Leash itself and stops it at the end)
  python tools/day.py lost --runs 10 --folder gemma      (another model, set in .env for Leash and the agent)
  python tools/day.py lost --runs 10 --sides prompt      (no fixes, only a line in the prompt about lost replies)
  python tools/day.py lost --runs 10 --sides message     (no fixes, only a clearer refusal of a repeat)

It can be stopped and started again: it counts what is already in the folder and only makes what is missing.
A run is left out and made again when it cannot answer the question: Gemini itself was down (no reply after
all waits, or Leash's own check could not run), or a lost or slow run where no payment got the fault.
Those runs stay in the files, and their number is printed at the end.
A run where the agent died although a model was only busy, before its waits were used up, is our own bug.
It counts as a run and as a failure (gave_up_early).
Gemini's free tier takes 15 requests a minute, so a run and its pause last at least a minute.
It stops when Gemini refuses two runs in a row, which means the daily quota is used up.

For the quota runs Leash runs twice, on ports 8000 (with the quota memory) and 8001 (without), because its own
safety check calls Gemini too. Both use the same database.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend import busy  # noqa: E402

MAX_EXTRA = 5  # runs made again per side of a scenario before giving up


TRIES = len(busy.AGENT_WAITS) + 1


def gave_up_early(r):
    """The agent died while a model was only busy, with tries left. Our bug, not Gemini's outage."""
    if not r.get("error"):
        return False
    tries = 0
    for call in reversed(r.get("calls") or []):
        outcome = call.split(": ")[1]
        if outcome == "200":
            break
        tries += outcome in ("no reply", *map(str, busy.BUSY))
    return 0 < tries < TRIES


def spoiled(r):
    no_fault = r["scenario"] in ("lost", "slow") and not r.get("fault_made")
    dead_gemini = bool(r.get("error")) and not gave_up_early(r)
    return dead_gemini or bool(r.get("check_failed")) or no_fault


def load(out):
    rows = []
    for p in sorted(glob.glob(str(out / "*-live.jsonl"))):
        rows += [json.loads(line) for line in open(p, encoding="utf8") if line.strip()]
    return rows


def count(rows, scenario, fixes):
    mine = [r for r in rows if r["scenario"] == scenario and r["fixes"] == fixes]
    bad = sum(1 for r in mine if spoiled(r))
    return len(mine) - bad, bad


def next_run(rows, scenarios, runs, sides=("off", "on")):
    """(scenario, fixes, number) of the next run to make, or None. Rounds first, then sides, so both sides keep pace."""
    for n in range(1, runs + 1):
        for s in scenarios:
            for fixes in (sides if n % 2 else sides[::-1]):
                good, bad = count(rows, s, fixes)
                if good < n and bad <= MAX_EXTRA:
                    return s, fixes, n
    return None


def port_for(fixes, scenarios):
    return 8001 if "quota" in scenarios and fixes == "off" else 8000


def environment(port):
    here = f"http://127.0.0.1:{port}"
    return {**os.environ, "PUBLIC_URL": here, "LEASH_URL": here, "LEASH_QUOTA_MEMORY": "0" if port == 8001 else "1",
            "PYTHONIOENCODING": "utf-8"}


def serve(port, out):
    """Starts Leash and waits until it answers."""
    here = f"http://127.0.0.1:{port}"
    try:
        httpx.get(f"{here}/health", timeout=2)
        sys.exit(f"Something already runs on port {port}. Stop it first, so the runs use a Leash with known settings.")
    except httpx.TransportError:
        pass
    log = open(out / f"server-{port}.log", "a", encoding="utf8")
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(port),
                          "--no-access-log"], cwd=ROOT, env=environment(port), stdout=log, stderr=log)
    for _ in range(60):
        try:
            if httpx.get(f"{here}/ready", timeout=2).status_code == 200:
                return p
        except httpx.TransportError:
            pass
        time.sleep(1)
    p.terminate()
    sys.exit(f"Leash did not start on port {port}. See {log.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenarios", nargs="+")
    ap.add_argument("--runs", type=int, default=10, help="good runs wanted per side of each scenario")
    ap.add_argument("--sides", default="off,on", help="off, on, prompt, message; with commas between them")
    ap.add_argument("--cycle", type=float, default=60, help="seconds a run and its pause last at least")
    ap.add_argument("--folder", default="live", help="folder inside runs/, one per model")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many runs (0: no limit)")
    args = ap.parse_args()
    args.sides = tuple(args.sides.split(","))
    # The clearer refusal is a setting of Leash itself, so those runs cannot share a Leash with the others
    if "message" in args.sides and len(args.sides) > 1:
        ap.error("run the side message on its own")
    os.environ["LEASH_CLEAR_REPEAT"] = "1" if args.sides == ("message",) else "0"
    out = ROOT / "runs" / args.folder
    out.mkdir(parents=True, exist_ok=True)
    servers = [serve(port, out) for port in sorted({port_for(f, args.scenarios) for f in args.sides})]
    try:
        make_runs(args, out)
    finally:
        for p in servers:
            p.terminate()


def make_runs(args, out):
    made = refused_in_a_row = 0
    while True:
        todo = next_run(load(out), args.scenarios, args.runs, args.sides)
        if todo is None or (args.limit and made >= args.limit):
            break
        s, fixes, number = todo
        before, started = len(load(out)), time.monotonic()
        p = subprocess.run([sys.executable, str(ROOT / "tools" / "scenarios.py"), "--live", "--scenario", s, "--fixes", fixes,
                            "--runs", "1", "--first", str(number), "--out", str(out)], cwd=ROOT, env=environment(port_for(fixes, args.scenarios)), capture_output=True, text=True,
                           encoding="utf8", errors="replace")
        rows = load(out)
        made += 1
        line = next((x for x in p.stdout.splitlines() if x.startswith("run ")), "no result: " + (p.stderr or p.stdout)[-300:])
        print(f"{datetime.now():%H:%M:%S} {s} fixes {fixes} {line}", flush=True)
        if len(rows) == before:
            print("The run left no record. Stopping so it can be looked at.")
            sys.exit(1)
        last = newest(out)
        refused_in_a_row = refused_in_a_row + 1 if "429" in str(last.get("error")) else 0
        if refused_in_a_row == 2:
            print("Gemini refused two runs in a row: today's quota is used up. Start again after 1 PM Pakistan time.")
            break
        time.sleep(max(5, args.cycle - (time.monotonic() - started)))
    rows = load(out)
    for s in args.scenarios:
        for fixes in args.sides:
            good, bad = count(rows, s, fixes)
            print(f"{s} fixes {fixes}: {good} good runs, {bad} left out")


def newest(out):
    p = max(out.glob("*-live.jsonl"), key=lambda p: p.stat().st_mtime)
    return json.loads(p.read_text(encoding="utf8").splitlines()[-1])


if __name__ == "__main__":
    main()

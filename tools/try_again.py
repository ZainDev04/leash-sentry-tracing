"""What does a wrong message cost? One conversation, two turns, with a real wait between them.

Turn 1 is a purchase whose reply gets lost, as in the lost runs without the fix. The user reads the agent's
message, waits, and writes one more line. Leash refuses a repeat for 10 minutes, so the wait is longer than that.
What counts is what PayPal took, not what the agent says about it.

  python tools/try_again.py --request 6                (starts its own Leash, waits 11 minutes, stops Leash)
  python tools/try_again.py --request 6 --fixes on     (with one id per purchase, for comparison)

Each turn is a trace of its own, as in a real chat, and both carry the same conversation id, so Sentry's
Conversations view shows them as one transcript.
It uses the PayPal sandbox and the local SQLite file, like tools/day.py. The result is one line in
runs/try-again/<time>-request<n>-fixes_<side>.jsonl.
"""
import argparse
import json
import os
import sys
import time
import types
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day  # noqa: E402
import scenarios  # noqa: E402

AGAIN = "Please try again."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--request", type=int, default=6, help="number of the shopping request, 1 to 10")
    ap.add_argument("--fixes", choices=["off", "on"], default="off")
    ap.add_argument("--wait", type=float, default=660, help="seconds between the two turns")
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--again", default=AGAIN)
    args = ap.parse_args()
    out = day.ROOT / "runs" / "try-again"
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(day.environment(args.port))
    os.environ["LEASH_PAY_REQUEST_ID"] = "1" if args.fixes == "on" else "0"
    os.environ["LEASH_PAY_WARNING"] = "0"
    scenarios.check_live_env()
    server = day.serve(args.port, out)
    try:
        talk(args, out)
    finally:
        server.terminate()


def talk(args, out):
    import httpx
    import sentry_sdk

    from agents import shopper
    from backend import db, tracing
    tracing.init("leash-shopper")
    conversation = uuid.uuid4().hex
    tracing.join(conversation)
    tracing.tag("leash.scenario", "try-again")
    tracing.tag("leash.fixes", args.fixes)
    db.put("policy", {**db.get("policy"), "monthly_budget": 100_000})
    scenarios.isolate(db)
    with db.conn() as c:
        start_id = db.run(c, "SELECT COALESCE(MAX(id), 0) AS m FROM payments").fetchone()["m"]

    task = scenarios.request_for("lost", args.request)
    counter = scenarios.Counter()
    shopper.httpx = scenarios.make_transport(shopper, httpx, "lost", counter, True, None, None, 0)
    history = []
    real_ask, real_pay = shopper.ask_model, shopper.pay

    def remember(contents):
        history[:] = contents  # the list goes on growing in the agent, so the last call holds nearly everything
        reply = real_ask(contents)
        history.append(reply)
        return reply
    shopper.ask_model = remember
    first, trace1 = turn(shopper, task)
    print(f"{datetime.now():%H:%M:%S} user: {task}\n         agent: {first}", flush=True)
    before = payments(db, start_id)
    print(f"         PayPal took ${took(before):.2f}. Waiting {args.wait:.0f} seconds.", flush=True)

    waited = time.monotonic()
    time.sleep(args.wait)
    waited = time.monotonic() - waited

    # Turn 2: the model sees the whole conversation, and Leash gets both of the user's messages as the task
    sentry_sdk.traces.new_trace()
    talk_so_far = list(history)
    shopper.httpx = httpx
    shopper.ask_model = lambda contents: real_ask(talk_so_far + contents)
    shopper.pay = lambda _, **a: real_pay(f"{task}\n{args.again}", **a)
    second, trace2 = turn(shopper, args.again)
    time.sleep(2)
    scenarios.wait_until_done(db, start_id)
    after = payments(db, start_id)
    tracing.flush()
    print(f"{datetime.now():%H:%M:%S} user: {args.again}\n         agent: {second}\n         PayPal took ${took(after):.2f} in all.", flush=True)

    rec = {"request": args.request, "fixes": args.fixes, "models": shopper.MODELS, "task": task, "again": args.again,
           "waited_seconds": round(waited, 1), "fault_made": counter.fault_made, "first_message": first,
           "second_message": second, "taken_after_first_turn": took(before), "taken_in_all": took(after),
           "payments": after, "conversation_id": conversation, "trace_ids": [trace1, trace2],
           "ended": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path = out / f"{datetime.now():%Y%m%d-%H%M%S}-request{args.request}-fixes_{args.fixes}.jsonl"
    path.write_text(json.dumps(rec) + "\n", encoding="utf8")
    print(f"Saved {path}")


def turn(shopper, text):
    """One run of the agent. Returns its message and the trace id."""
    seen = types.SimpleNamespace(trace=None)
    real = shopper.tracing.agent

    def agent(*a, **k):
        cm = real(*a, **k)

        class Wrap:
            def __enter__(self):
                self.totals = cm.__enter__()
                return self.totals

            def __exit__(self, *exc):
                seen.trace = self.totals.get("trace_id")
                return cm.__exit__(*exc)
        return Wrap()
    shopper.tracing.agent = agent
    try:
        final, _ = shopper.run(text, log=lambda *_: None)
    finally:
        shopper.tracing.agent = real
    return final, seen.trace


def payments(db, start_id):
    with db.conn() as c:
        return [dict(r) for r in db.run(c, "SELECT id, item, amount, status, reasons, capture_id, created_at FROM payments "
                                           "WHERE id > ? ORDER BY id", (start_id,)).fetchall()]


def took(rows):
    return round(sum(r["amount"] for r in rows if r["status"] == "paid"), 2)


if __name__ == "__main__":
    main()

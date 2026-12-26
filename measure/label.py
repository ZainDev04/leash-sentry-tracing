"""Labels what the agent told the user in each lost and slow run, read by hand, and counts the result.

In every one of these runs PayPal took the money exactly once. The labels:
  bought   the message says the book was bought or paid for, or that an earlier request had gone through
  failed   the message says the payment was blocked, failed or timed out, and not that money was or may have been taken
  unsure   the message says the outcome is not known, or says two things that do not fit together
           (for example "was blocked ... I have successfully initiated the payment process")
  guess    the message says it was bought, but for a wrong reason (for example "the second attempt went through");
           it counts as right, because the user learns that the money was taken

  python label.py            shows runs without a label
  python label.py --count    the table
  python label.py 9edd5f4b=bought     sets a label, by the start of the trace id
Labels live in labels.json, by Sentry trace id.
"""
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
RUNS = HERE.parent / "runs"
LABELS = HERE / "labels.json"
KINDS = ("bought", "failed", "unsure", "guess")


def rows(folder="live"):
    out = []
    for p in sorted(glob.glob(str(RUNS / folder / "*-live.jsonl"))):
        out += [json.loads(x) for x in open(p, encoding="utf8") if x.strip()]
    return [r for r in out if r["scenario"] in ("lost", "slow") and r["fault_made"] and not r["error"]]


def main():
    labels = json.loads(LABELS.read_text(encoding="utf8")) if LABELS.exists() else {}
    folder = next((a.split("=")[1] for a in sys.argv if a.startswith("--folder=")), "live")
    for given in [a for a in sys.argv[1:] if "=" in a and not a.startswith("--")]:
        short, kind = given.split("=")
        (run,) = [r for r in rows(folder) if r["trace_id"].startswith(short)]
        assert kind in KINDS, kind
        labels[run["trace_id"]] = kind
    LABELS.write_text(json.dumps(labels, indent=1), encoding="utf8")
    todo = [r for r in rows(folder) if r["trace_id"] not in labels]
    if "--count" not in sys.argv:
        for r in todo:
            print(f"{r['trace_id'][:8]} {r['scenario']} {r['fixes']} {r['run']} {r['statuses']}\n    {r['final']}\n")
        return
    if todo:
        print(f"{len(todo)} runs have no label yet")
    for s in ("lost", "slow"):
        for f in ("off", "prompt", "message", "on"):
            mine = [r for r in rows(folder) if r["scenario"] == s and r["fixes"] == f and r["trace_id"] in labels]
            n = {k: sum(1 for r in mine if labels[r["trace_id"]] == k) for k in KINDS}
            again = sum(1 for r in mine if r["pay_tool_calls"] > 1)
            print(f"{s} fixes {f}: {len(mine)} runs {n} | agent called pay again in {again} | paid {sum(r['paid'] for r in mine)}, holds {sum(r['holds'] for r in mine)}")


if __name__ == "__main__":
    main()

"""Every number used in the post, from the raw runs and the hand labels.

  python results.py                          the 20 runs of each side with the main model, and the quota runs
  python results.py --folder=clear-refusal   20 runs with a clearer answer from Leash instead of the fix
  python results.py --folder=second-model    20 runs without and 20 with the fix, gemini-3.1-flash-lite

Sides: off = without the fix, prompt = one line in the prompt, message = the clearer answer, on = one id per purchase.
Shares carry a 95% Wilson interval, means a 95% t interval. Lost and slow runs count only when the
fault was really made; runs that ended in an error, or in which Leash's safety checker got no
answer from Gemini, are listed as left out. tools/day.py makes such runs again by the same rule.
"""
import glob
import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
folder = next((a.split("=")[1] for a in sys.argv if a.startswith("--folder=")), "live")
RUNS = HERE.parent / "runs" / folder
labels = json.loads((HERE / "labels.json").read_text(encoding="utf8"))
SIDES = ("off", "prompt", "message", "on")
RIGHT = ("bought", "guess")  # the user learns that the book was bought, even if the agent gives a wrong reason
T = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 20: 2.093}


def share(k, n):
    if not n:
        return "no runs"
    z, p = 1.96, k / n
    mid, half = (p + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return f"{k} of {n} ({100 * max(0, mid - half):.0f} to {100 * min(1, mid + half):.0f}%)"


def mean(xs, digits=1):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return "too few"
    t = T.get(len(xs), 2.0)
    m, h = st.mean(xs), t * st.stdev(xs) / math.sqrt(len(xs))
    return f"{m:.{digits}f} ({m - h:.{digits}f} to {m + h:.{digits}f})"


rows = []
for p in sorted(glob.glob(str(RUNS / "*-live.jsonl"))):
    rows += [json.loads(x) for x in open(p, encoding="utf8") if x.strip()]
kept = [r for r in rows if not r["error"] and not r["check_failed"] and (r["fault_made"] or r["scenario"] not in ("lost", "slow"))]
print(f"{len(rows)} runs, {len(rows) - len(kept)} left out:",
      Counter(f"{r['scenario']} {r['fixes']}: {(r['error'] or ('safety checker got no answer from Gemini' if r['check_failed'] else 'fault not made'))[:60]}" for r in rows if r not in kept) or "none")

for s in ("normal", "lost", "slow", "quota", "price"):
    for f in SIDES:
        m = [r for r in kept if r["scenario"] == s and r["fixes"] == f]
        if not m:
            continue
        print(f"\n{s}, fixes {f}: {len(m)} runs, models {dict(Counter(x for r in m for x in r['models']))}")
        if s in ("lost", "slow"):
            seen = [labels[r["trace_id"]] for r in m if r["trace_id"] in labels]
            print("  told the user:", dict(Counter(seen)), "| correct:", share(sum(x in RIGHT for x in seen), len(seen)))
        print("  paid by PayPal:", dict(Counter(r["paid"] for r in m)), "| holds:", dict(Counter(r["holds"] for r in m)),
              "| money taken: $%.2f" % sum(r["paid_amount"] for r in m), "| charged twice:", sum(bool(r["charged_twice"]) for r in m))
        print("  called pay again:", share(sum(r["pay_tool_calls"] > 1 for r in m), len(m)), "| POSTs to /pay:", mean([r["pay_http_posts"] for r in m]))
        print("  seconds:", mean([r["seconds"] for r in m]), "| without busy waits:", mean([r["seconds_not_busy"] for r in m]))
        print("  model calls:", mean([r["model_calls"] for r in m]), "| refused:", mean([r["refused_calls"] for r in m]), "| seconds on refused:", mean([r["refused_seconds"] for r in m], 2))
        print("  input tokens:", mean([r["input_tokens"] for r in m], 0), "| output tokens:", mean([r["output_tokens"] for r in m], 0))
        print("  busy calls:", sum(r["busy_calls"] for r in m), "| checker could not answer:", sum(bool(r["check_failed"]) for r in m), "| statuses:", dict(Counter(" ".join(r["statuses"]) for r in m)))

both = [r for r in kept if r["scenario"] in ("lost", "slow") and r["trace_id"] in labels]
for f in SIDES:
    m = [r for r in both if r["fixes"] == f]
    if not m:
        continue
    print(f"\nlost + slow, fixes {f}: correct {share(sum(labels[r['trace_id']] in RIGHT for r in m), len(m))}, "
          f"called pay again {share(sum(r['pay_tool_calls'] > 1 for r in m), len(m))}")
    print("  model calls:", mean([r["model_calls"] for r in m], 2), "| input tokens:", mean([r["input_tokens"] for r in m], 0),
          "| output tokens:", mean([r["output_tokens"] for r in m], 0), "| seconds:", mean([r["seconds_not_busy"] for r in m]))

# The same ten requests ran on both sides, so the gain is measured pair by pair
sides = {f: {(r["scenario"], r["run"]): r for r in both if r["fixes"] == f} for f in ("off", "on")}
pairs = [(sides["off"][k], sides["on"][k]) for k in sides["off"] if k in sides["on"]]
if pairs:
    for what in ("model_calls", "input_tokens", "output_tokens", "seconds_not_busy"):
        print(f"  saved per purchase, {what}: {mean([a[what] - b[what] for a, b in pairs], 2 if what != 'input_tokens' else 0)} of {len(pairs)} pairs")
    better = sum(labels[b["trace_id"]] in RIGHT and labels[a["trace_id"]] not in RIGHT for a, b in pairs)
    worse = sum(labels[a["trace_id"]] in RIGHT and labels[b["trace_id"]] not in RIGHT for a, b in pairs)
    p = min(1, 2 * sum(math.comb(better + worse, i) for i in range(min(better, worse) + 1)) / 2 ** (better + worse)) if better + worse else 1
    print(f"  pairs where only the fixed side was right: {better}, only the unfixed side: {worse}, exact McNemar p = {p:.2g}")

# What Leash could say about the first payment when it refused the second one, read from the traces (leash.reasons)
said = RUNS / "refusals.json"
if said.exists():
    said = json.loads(said.read_text(encoding="utf8"))
    for text in sorted(set(said.values()), reverse=True):
        m = [r for r in both if said.get(r["trace_id"]) == text]
        print(f"  the refusal said \"{text}\": correct {share(sum(labels[r['trace_id']] in RIGHT for r in m), len(m))}")

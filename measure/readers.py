"""Blind reading of the agent's final messages.

  python readers.py                          builds read-messages.html from the lost and slow runs, with or without
                                             the fix, in a mixed order and without any sign of which is which
  python readers.py answers/reader.txt            compares the readers with each other and with labels.json
"""
import hashlib
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import label

HERE = Path(__file__).parent
code = lambda run: hashlib.sha256(run["trace_id"].encode()).hexdigest()[:8]


def build(runs):
    messages = sorted(({"id": code(r), "ask": r["task"], "said": r["final"].replace("**", "").strip()} for r in runs), key=lambda m: m["id"])
    mark = hashlib.sha256("".join(m["id"] for m in messages).encode()).hexdigest()[:8]
    data = json.dumps({"set": mark, "messages": messages}, ensure_ascii=False).replace("</", "<\\/")
    page = (HERE / "read-messages.src.html").read_text(encoding="utf8").replace("/*DATA*/", data)
    (HERE / "read-messages.html").write_text(page, encoding="utf8", newline="\n")
    print(f"read-messages.html: {len(messages)} messages, set {mark}")


def kappa(a, b, ids):
    same = sum(a[i] == b[i] for i in ids) / len(ids)
    ca, cb = Counter(a[i] for i in ids), Counter(b[i] for i in ids)
    chance = sum(ca[k] * cb[k] for k in ca) / len(ids) ** 2
    return 1.0 if chance == 1 else (same - chance) / (1 - chance)


def compare(files, runs):
    by_code = {code(r): r for r in runs}
    labels = json.loads(label.LABELS.read_text(encoding="utf8"))
    # a reader cannot know that a "bought" rests on a wrong reason, so "guess" counts as "bought" here
    readers = {"labels.json": {c: {"guess": "bought"}.get(labels[r["trace_id"]], labels[r["trace_id"]]) for c, r in by_code.items() if r["trace_id"] in labels}}
    for f in files:
        d = json.loads(Path(f).read_text(encoding="utf8"))
        readers[d["reader"]] = d["answers"]
        print(f"{d['reader']}: {len(set(d['answers']) & set(by_code))} of {len(by_code)} messages read")
    for (n1, a), (n2, b) in combinations(readers.items(), 2):
        ids = sorted(set(a) & set(b) & set(by_code))
        if ids:
            print(f"{n1} and {n2}: same answer in {sum(a[i] == b[i] for i in ids)} of {len(ids)}, Cohen's kappa {kappa(a, b, ids):.2f}")
    print()
    for c, r in by_code.items():
        given = {n: a[c] for n, a in readers.items() if c in a}
        if len(set(given.values())) > 1:
            print(f"{r['trace_id'][:8]} {r['scenario']} fixes {r['fixes']} {given}\n    {r['final']}\n")


if __name__ == "__main__":
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    compare(files, label.rows()) if files else build(label.rows())

"""Builds the page "Was your money taken?" from the raw run records and the labels.   python page.py

The page has two parts: five real messages with one question, and every counted purchase as a square to open.
Nothing on it is typed in by hand except the wording around the data: messages, amounts and steps come from
runs/*/*-live.jsonl, the colours from labels.json. It is one file without a server, so it cannot go down.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
RUNS = next(p for p in (HERE.parent / "runs", HERE.parent / "leash-traced" / "runs") if p.exists())
OUT = HERE.parent / "docs" / "index.html" if (HERE.parent / "docs").exists() else HERE / "page.html"
LABELS = json.loads((HERE / "labels.json").read_text(encoding="utf8"))
REFUSALS = json.loads((RUNS / "clear-refusal" / "refusals.json").read_text(encoding="utf8"))  # what Leash said there, from the traces

# The five messages of the question, all from runs without the fix: three wrong ones, one that only speaks of a
# timeout, one that got it right. That is about the mix of all twenty.
QUIZ = ["7c3999a5", "d4e587f6", "c452c54f", "b63fd096", "aebce366"]

FOLDERS = [("live", "gemini-3.5-flash-lite"), ("clear-refusal", "gemini-3.5-flash-lite"), ("second-model", "gemini-3.1-flash-lite")]
SIDES = [
    ("off", "Without the fix", "The agent sees a timeout and decides by itself what to do."),
    ("prompt", "A line in the prompt", "The agent is told that a payment which timed out may have gone through."),
    ("message", "A clearer refusal", "When the agent asks again, Leash says what became of the first payment."),
    ("on", "One id per purchase", "The agent's code asks again with the same id and gets the first payment back."),
]

# The words that carry the claim, marked on the page. The first pattern that fits wins.
CLAIMS = {
    "failed": [r"Leash blocked the (?:second )?payment(?: attempt)?", r"(?:the |The )?(?:payment|purchase|transaction|second attempt|order)[^.]{0,60}? (?:was|were|been|is) (?:\w+ )?blocked",
               r"blocked the transaction", r"was blocked", r"(?:the )?payment requests? timed out", r"timed out", r"returned a timeout"],
    "unsure": [r"did not provide a confirmation of the payment", r"successfully initiated the (?:payment )?process", r"the outcome (?:of [^.]{0,40})?is (?:currently )?(?:not known|unknown)", r"may (?:still )?have gone through", r"(?:is|remains) (?:currently )?(?:not known|unknown|uncertain|unconfirmed)",
               r"timed out, and a subsequent retry was blocked", r"(?:still|currently) being processed", r"registered it as successfully processing", r"successfully logged the purchase request",
               r"was blocked", r"timed out"],
    "bought": [r"had already successfully gone through", r"was successfully processed", r"the transaction went through successfully", r"the payment was processed", r"The payment was successfully submitted",
               r"(?:already )?went through", r"(?:have |has been |was )?(?:successfully )?(?:purchased|bought|ordered)", r"(?:was|is) (?:complete|completed|paid|successful)", r"success\w*"],
}


def number(n):
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


def steps(r):
    """What really happened, in order, in words."""
    amount, first, more = f"${r['paid_amount']:.2f}", r["items_paid"][0], r["statuses"][1:]
    out = ([f"The agent asks to pay. PayPal takes {amount}.", "Leash's reply gets lost, so the agent sees a timeout."] if r["scenario"] == "lost" else
           ["The agent asks to pay and stops waiting after 5 seconds.", f"The payment goes on without it. PayPal takes {amount}."])
    if r["trace_id"].startswith("d71cf963"):  # the one purchase with the fix that got no answer in time; times from its trace
        return ["The agent asks to pay and stops waiting after 5 seconds.",
                f"Gemini hangs in Leash's safety check, so the payment takes 31.5 seconds. PayPal takes {amount}.",
                "The agent's code asks again, twice, with the same id, and gives up after 19 seconds."]
    if r["fixes"] == "on":
        again = r["pay_http_posts"] - 1
        return out + [f"Its code asks again{'' if again == 1 else ', ' + number(again) + ','} with the same id. Leash answers with the first payment: paid."]
    tried = r.get("items_tried")
    repeats = sum(i == first for i in tried[1:]) if tried else len(more)
    others = len(more) - repeats
    if r["trace_id"].startswith("aebce366"):  # recorded before items_tried existed; read in its trace
        repeats, others = 1, 2
    if not more:
        return out + ["Its prompt tells it not to ask again, so it does not." if r["fixes"] == "prompt" else "It does not ask again."]
    refused = "Leash refuses the repeat"
    if r["fixes"] == "message":
        refused += " and says that the first payment " + {"went through": "went through", "still being processed": "is still being processed"}[REFUSALS[r["trace_id"]]]
    out.append(f"The agent asks again{'' if repeats == 1 else ', ' + number(repeats)}. {refused}.")
    if others:
        out.append(f"It tries to buy another book, {number(others)}. Leash stops that too: the page hides instructions for AI agents.")
    return out


def bars(r):
    """The purchase as rows on the seam: [left colour, left seconds, right colour, right seconds].

    Order and number of the steps are this run's. The lengths are the averages of the ten normal purchases in Sentry,
    because the run records hold no times for single steps."""
    chat, read = ["m", 1.75, "", 0], ["r", .35, "r", .35]
    paying = [["", 0, "l", .35], ["", 0, "l", .35], ["", 0, "p", 2.76], ["", 0, "m", 2.5], ["", 0, "p", 2.07]]
    pays = r["pay_tool_calls"]
    rows = [chat]
    for _ in range(r["model_calls"] - pays - 1):
        rows += [read, chat]
    rows += [["x", 8.23, "x", 8.23], *paying]
    if r["fixes"] == "on":
        rows += [["p", .6, "p", .6]] * (r["pay_http_posts"] - 1)
    rows.append(chat)
    for _ in range(pays - 1):
        rows += [["x", .6, "x", .6], chat]
    return rows


def main():
    runs, seen = [], set()
    for folder, model in FOLDERS:
        for p in sorted((RUNS / folder).glob("*-live.jsonl")):
            for line in p.read_text(encoding="utf8").splitlines():
                r = json.loads(line)
                if r["scenario"] not in ("lost", "slow") or r["error"] or r["check_failed"] or not r["fault_made"] or r["trace_id"] not in LABELS:
                    continue
                assert r["models"] == [model] and r["paid"] == 1 and not r["charged_twice"] and r["trace_id"] not in seen, r["trace_id"]
                seen.add(r["trace_id"])
                said = re.sub(r"\s+", " ", r["final"].replace("*", "")).strip()
                kind = {"guess": "bought"}.get(LABELS[r["trace_id"]], LABELS[r["trace_id"]])
                claim = next((m.group(0) for c in CLAIMS[kind] if (m := re.search(c, said))), "")
                if not claim:
                    print("no words to mark:", r["trace_id"][:8], kind, said)
                runs.append({"id": r["trace_id"][:8], "model": model, "side": r["fixes"], "kind": kind, "ask": r["task"], "said": said,
                             "claim": claim, "amount": f"${r['paid_amount']:.2f}", "steps": steps(r), "bars": bars(r)})
    order = ["bought", "unsure", "failed"]
    rows = []
    for model in dict.fromkeys(m for _, m in FOLDERS):
        for side, title, note in SIDES:
            mine = sorted((r for r in runs if r["model"] == model and r["side"] == side), key=lambda r: order.index(r["kind"]))
            if mine:
                rows.append({"model": model, "title": title, "note": note, "runs": mine})
    by_id = {r["id"]: r for r in runs}
    # A user who believes the message and asks again after the ten minutes in which Leash refuses a repeat
    again = [json.loads(p.read_text(encoding="utf8")) for p in sorted((RUNS / "try-again").glob("*-fixes_off.jsonl"))]
    a = next(r for r in again if r["request"] == 6)
    assert all(r["fault_made"] and round(r["taken_in_all"], 2) == round(2 * r["taken_after_first_turn"], 2) for r in again)
    said = a["second_message"].strip()
    claim = "went through without any issues"
    assert claim in said and a["again"] == "Please try again." and 655 <= a["waited_seconds"] <= 665
    chat = ["m", 1.75, "", 0]
    data = {"rows": rows, "quiz": [by_id[i] for i in QUIZ],
            "again": {"said": said, "claim": claim, "once": f"${a['taken_after_first_turn']:.2f}", "twice": f"${a['taken_in_all']:.2f}",
                      # its trace: one model call, the payment, one more model call
                      "bars": [chat, ["p", 8.23, "p", 8.23], ["", 0, "l", .35], ["", 0, "l", .35], ["", 0, "p", 2.76], ["", 0, "m", 2.5], ["", 0, "p", 2.07], chat]}}
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = (HERE / "page.src.html").read_text(encoding="utf8").replace("/*DATA*/null", text).replace("{{N}}", str(len(runs)))
    OUT.write_text(page, encoding="utf8", newline="\n")
    print(f"{OUT.name}: {len(runs)} purchases in {len(rows)} rows, {len(page) // 1024} KB")
    for row in rows:
        print("  ", row["model"], "|", row["title"], {k: sum(r["kind"] == k for r in row["runs"]) for k in order if any(r["kind"] == k for r in row["runs"])})


if __name__ == "__main__":
    main()

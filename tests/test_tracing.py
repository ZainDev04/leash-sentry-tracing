"""Sentry tracing: one agent purchase gives the span tree Sentry's AI agent views expect."""
import contextvars
import json
import subprocess
import sys
from pathlib import Path

from backend import tracing


def spans():
    out = subprocess.run([sys.executable, str(Path(__file__).with_name("trace_check.py"))],
                         capture_output=True, text=True, timeout=120, check=True).stdout.splitlines()
    head = json.loads(out[0])
    return head, [json.loads(line) for line in out[1:]]


def a(span, key):
    v = span["attributes"].get(key)
    return v["value"] if isinstance(v, dict) and "value" in v else v


def test_agent_trace_shape():
    head, ss = spans()
    assert head["final"] == "Bought Python 101 for $25."
    ops = [a(s, "sentry.op") for s in ss]
    root = next(s for s in ss if a(s, "sentry.op") == "gen_ai.invoke_agent")
    assert root["name"] == "invoke_agent Leash Shopper"
    assert a(root, "gen_ai.agent.name") == "Leash Shopper"
    # one trace, every other span is a child of the agent span
    assert {s["trace_id"] for s in ss} == {root["trace_id"]}
    assert all(s.get("parent_span_id") == root["span_id"] for s in ss if s is not root)

    chats = [s for s in ss if a(s, "sentry.op") == "gen_ai.chat"]
    tools = [s for s in ss if a(s, "sentry.op") == "gen_ai.execute_tool"]
    assert ops.count("gen_ai.chat") == 4 and len(tools) == 2
    assert [t["name"] for t in tools] == ["execute_tool read_page", "execute_tool pay"]

    # the refused request shows as an error with its reason, then the fallback model answers
    assert chats[0]["status"] == "error" and a(chats[0], "leash.fallback_reason") == "quota"
    assert a(chats[1], "gen_ai.request.model") == "gemini-3.1-flash-lite"

    # tokens: thinking counts as output; the agent span holds the run's totals
    ok = [c for c in chats if c["status"] == "ok"]
    assert all(a(c, "gen_ai.usage.input_tokens") == 1200 and a(c, "gen_ai.usage.output_tokens") == 100 for c in ok)
    assert a(root, "gen_ai.usage.input_tokens") == 3600
    assert a(root, "gen_ai.usage.output_tokens") == 300
    assert a(root, "leash.llm_calls") == 3
    assert a(root, "leash.payments_paid") == 1

    pay = tools[1]
    assert json.loads(a(pay, "gen_ai.tool.call.arguments"))["amount"] == 25
    assert json.loads(a(pay, "gen_ai.tool.call.result"))["status"] == "paid"
    # store pages are not copied into the trace, only their size
    assert "html" not in json.loads(a(tools[0], "gen_ai.tool.call.result"))


def test_transcript_shows_the_request_and_the_tool_results():
    _, ss = spans()
    seen = [json.loads(a(s, "gen_ai.input.messages"))[0] for s in ss if a(s, "sentry.op") == "gen_ai.chat"]
    assert seen[0]["role"] == "user" and seen[0]["parts"][0]["type"] == "text" and seen[0]["parts"][0]["content"]
    answers = [m["parts"][0] for m in seen if m["role"] == "tool"]
    assert answers and all(p["type"] == "tool_call_response" and "html" not in p["response"] for p in answers)


def test_one_purchase_is_one_conversation():
    _, ss = spans()
    ids = {a(s, "gen_ai.conversation.id") for s in ss}
    assert len(ids) == 1 and None not in ids


def test_tags_can_be_searched_on_every_span():
    _, ss = spans()
    assert {a(s, "leash.scenario") for s in ss} == {"check"}


def test_a_payment_carries_its_conversation(monkeypatch):
    seen = {}
    monkeypatch.setattr(tracing, "tag", seen.__setitem__)
    contextvars.copy_context().run(tracing.join, "7aca702f")
    assert seen == {"leash.conversation": "7aca702f"}
    seen.clear()
    contextvars.copy_context().run(tracing.join, "not an id")
    assert seen == {}

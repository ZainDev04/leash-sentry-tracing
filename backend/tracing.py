"""Sentry agent tracing for Leash and its shopping agent.

Off unless SENTRY_DSN is set (or SENTRY_SPOTLIGHT for a local viewer), so tests and normal runs are
unchanged. Spans follow Sentry's AI agent conventions: one gen_ai.invoke_agent span per agent run,
a gen_ai.chat span per model request (one per model tried, so fallbacks show up) and a
gen_ai.execute_tool span per tool call. Leash's own steps (page check, rules, PayPal hold, AI check,
capture) get plain spans under the /pay request, and the shopper's HTTP call to /pay carries the
trace header, so one purchase is one trace across both processes.
"""
import contextvars
import json
import os
import uuid
from contextlib import contextmanager, nullcontext

import sentry_sdk

ENABLED = False
PROVIDER = "gcp.gemini"
# The agent run in progress: (name, token totals), so model calls inside it add to its totals
_current = contextvars.ContextVar("leash_agent", default=None)
# A conversation started in another process (the shopper), sent along with its /pay request
_joined = contextvars.ContextVar("leash_conversation", default=None)


def init(service):
    """Call once at start-up. service names the process in Sentry (leash-api, leash-shopper)."""
    global ENABLED
    dsn = os.getenv("SENTRY_DSN", "")
    spotlight = os.getenv("SENTRY_SPOTLIGHT", "")
    if not dsn and not spotlight:
        return False
    sentry_sdk.init(
        dsn=dsn or None,
        spotlight=spotlight or None,
        environment=os.getenv("SENTRY_ENVIRONMENT", "local"),
        release=os.getenv("SENTRY_RELEASE") or None,
        server_name=service,
        traces_sample_rate=1.0,
        # A chat agent is quiet between two messages. Without this the connection dies meanwhile,
        # and the first spans after the pause never reach Sentry.
        keep_alive=True,
        # Prompts and replies hold store pages and the user's task, which is what we need to see
        # in a local test; turn these off before tracing real users.
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    )
    sentry_sdk.set_tag("service", service)
    ENABLED = True
    return True


def _json(value, limit=20_000):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "...[cut]"


def _messages(contents):
    """Gemini's messages in the form Sentry's transcript reads (OpenTelemetry's GenAI message parts).

    Store pages are left out, only their size is kept."""
    out = []
    for c in contents:
        role, parts = {"model": "assistant"}.get(c.get("role"), c.get("role") or "user"), []
        for p in c.get("parts", []):
            if "functionResponse" in p:
                r = p["functionResponse"]
                answer = {k: v for k, v in r["response"].items() if k != "html"}
                if "html" in r["response"]:
                    answer["html_chars"] = len(r["response"]["html"])
                role = "tool"
                parts.append({"type": "tool_call_response", "id": r["name"], "response": answer})
            elif "functionCall" in p:
                parts.append({"type": "tool_call", "id": p["functionCall"].get("name"),
                              "name": p["functionCall"].get("name"), "arguments": p["functionCall"].get("args", {})})
            elif "type" in p:
                parts.append(p)
            elif p.get("text"):
                parts.append({"type": "reasoning" if p.get("thought") else "text", "content": p["text"]})
        out.append({"role": role, "parts": parts})
    return out


def span(name, op, **attrs):
    """A plain span, or nothing when tracing is off."""
    if not ENABLED:
        return nullcontext(None)
    return sentry_sdk.start_span(name=name, attributes={"sentry.op": op, **_clean(attrs)})


def _clean(attrs):
    out = {}
    for k, v in attrs.items():
        if v is None:
            continue
        out[k] = v if isinstance(v, (str, int, float, bool)) else _json(v)
    return out


@contextmanager
def agent(name, model, task=None, system=None, tools=None, conversation_id=None):
    """gen_ai.invoke_agent: the whole run of one agent. Yields a dict to add totals to."""
    totals = {"input": 0, "output": 0, "calls": 0}
    if not ENABLED:
        yield totals
        return
    running = _current.get()
    # One purchase is one conversation in Sentry's Conversations view; a nested agent joins its parent's
    conversation_id = conversation_id or (running[2] if running else None) or _joined.get() or uuid.uuid4().hex
    totals["conversation_id"] = conversation_id
    token = _current.set((name, totals, conversation_id))
    attrs = {
        "sentry.op": "gen_ai.invoke_agent",
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.provider.name": PROVIDER,
        "gen_ai.agent.name": name,
        "gen_ai.request.model": model,
        "gen_ai.conversation.id": conversation_id,
    }
    if task is not None:
        attrs["gen_ai.input.messages"] = _json([{"role": "user", "parts": [{"type": "text", "content": task}]}])
    if system:
        attrs["gen_ai.system_instructions"] = _json([{"type": "text", "content": system}])
    if tools:
        attrs["gen_ai.tool.definitions"] = _json(tools)
    with sentry_sdk.start_span(name=f"invoke_agent {name}", attributes=attrs) as s:
        totals["trace_id"] = getattr(s, "trace_id", None)
        try:
            yield totals
        finally:
            s.set_attributes({
                "gen_ai.usage.input_tokens": totals["input"],
                "gen_ai.usage.output_tokens": totals["output"],
                "gen_ai.usage.total_tokens": totals["input"] + totals["output"],
                "leash.llm_calls": totals["calls"],
            })
            if totals.get("final"):
                s.set_attribute("gen_ai.output.messages", _json(
                    [{"role": "assistant", "parts": [{"type": "text", "content": totals["final"]}]}]))
            _current.reset(token)


def usage(body):
    """Token counts from a Gemini generateContent reply. Thinking tokens count as output."""
    u = (body or {}).get("usageMetadata") or {}
    inp = int(u.get("promptTokenCount") or 0)
    out = int(u.get("candidatesTokenCount") or 0) + int(u.get("thoughtsTokenCount") or 0)
    return inp, out, int(u.get("thoughtsTokenCount") or 0), int(u.get("cachedContentTokenCount") or 0)


@contextmanager
def chat(model, agent_name=None, messages=None, totals=None, temperature=None):
    """gen_ai.chat: one model request. Yields a function to call with the HTTP response."""
    if not ENABLED:
        yield lambda r: None
        return
    running = _current.get()
    if running:
        agent_name = agent_name or running[0]
        totals = totals if totals is not None else running[1]
        attrs_conv = running[2]
    else:
        attrs_conv = None
    agent_name = agent_name or "Leash"
    attrs = {
        "sentry.op": "gen_ai.chat",
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": PROVIDER,
        "gen_ai.request.model": model,
        "gen_ai.agent.name": agent_name,
    }
    if attrs_conv:
        attrs["gen_ai.conversation.id"] = attrs_conv
    if temperature is not None:
        attrs["gen_ai.request.temperature"] = temperature
    if messages is not None:
        attrs["gen_ai.input.messages"] = _json(_messages(messages))
    with sentry_sdk.start_span(name=f"chat {model}", attributes=attrs) as s:
        def record(r):
            s.set_attribute("http.response.status_code", r.status_code)
            if r.status_code >= 400:
                s.status = "error"
                s.set_attribute("error.type", f"http_{r.status_code}")
                # Quota and overload replies make the agent try the next model; count them
                s.set_attribute("leash.fallback_reason", {429: "quota", 500: "server", 503: "busy"}.get(r.status_code, "other"))
                return
            body = r.json()
            inp, out, thoughts, cached = usage(body)
            s.set_attributes({
                "gen_ai.response.model": body.get("modelVersion") or model,
                "gen_ai.usage.input_tokens": inp,
                "gen_ai.usage.output_tokens": out,
                "gen_ai.usage.total_tokens": inp + out,
                "gen_ai.usage.reasoning.output_tokens": thoughts,
                "gen_ai.usage.cache_read.input_tokens": cached,
            })
            if body.get("responseId"):
                s.set_attribute("gen_ai.response.id", body["responseId"])
            cand = (body.get("candidates") or [{}])[0]
            if cand.get("finishReason"):
                s.set_attribute("gen_ai.response.finish_reasons", _json([cand["finishReason"]]))
            parts = (cand.get("content") or {}).get("parts") or []
            out_parts = []
            for p in parts:
                if "functionCall" in p:
                    out_parts.append({"type": "tool_call", "name": p["functionCall"].get("name"),
                                      "arguments": p["functionCall"].get("args", {})})
                elif p.get("text") and not p.get("thought"):
                    out_parts.append({"type": "text", "content": p["text"]})
            s.set_attribute("gen_ai.output.messages", _json([{"role": "assistant", "parts": out_parts}]))
            if totals is not None:
                totals["input"] += inp
                totals["output"] += out
                totals["calls"] += 1
        try:
            yield record
        except Exception as e:
            # No reply at all, so record() never ran
            s.set_attribute("error.type", type(e).__name__)
            s.set_attribute("leash.fallback_reason", "no_reply")
            raise


@contextmanager
def tool(name, arguments, description=None):
    """gen_ai.execute_tool: one tool call. Yields a function to call with the result."""
    if not ENABLED:
        yield lambda result, failed=False: None
        return
    attrs = {
        "sentry.op": "gen_ai.execute_tool",
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": name,
        "gen_ai.tool.call.arguments": _json(arguments),
    }
    if description:
        attrs["gen_ai.tool.description"] = description
    running = _current.get()
    if running:
        attrs["gen_ai.conversation.id"] = running[2]
    with sentry_sdk.start_span(name=f"execute_tool {name}", attributes=attrs) as s:
        def record(result, failed=False):
            s.set_attribute("gen_ai.tool.call.result", _json(result))
            if failed:
                s.status = "error"
                kind = str(result.get("error", "")).split(":")[0]  # "ReadTimeout: ..." from a lost reply
                s.set_attribute("error.type", kind if kind.isidentifier() else "tool_error")
        yield record


def join(conversation_id):
    """Agents started after this belong to that conversation."""
    if conversation_id and len(conversation_id) <= 64 and conversation_id.replace("-", "").isalnum():
        _joined.set(conversation_id)
        tag("leash.conversation", conversation_id)  # so Sentry can count the payments of one conversation


def conversation():
    """The conversation of the agent running now, to send to another service."""
    running = _current.get()
    return running[2] if running else None


def tag(key, value):
    """A searchable value for this purchase (payment id, verdict, scenario).

    A tag alone is not enough: Sentry's trace search looks at span attributes, and a tag is not one.
    set_attribute puts the value on every span that ends from here on."""
    if ENABLED:
        sentry_sdk.set_tag(key, value)
        sentry_sdk.set_attribute(key, value)


def attr(key, value):
    """Attribute on the current span."""
    if ENABLED:
        s = sentry_sdk.get_current_span()
        if s is not None:
            s.set_attribute(key, value if isinstance(value, (str, int, float, bool)) else _json(value))


def flush():
    if ENABLED:
        sentry_sdk.flush(timeout=10)

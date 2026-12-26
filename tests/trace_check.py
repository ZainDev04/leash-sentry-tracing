"""Runs one shopping agent purchase with tracing on, Gemini and Leash faked, and prints every span
Sentry would receive as JSON lines. Run by test_tracing.py in its own process, so the Sentry set-up
does not leak into the other tests."""
import json
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["LLM_API_KEY"] = "unused"
os.environ["LLM_MODEL"] = "gemini-3.5-flash,gemini-3.1-flash-lite"

import sentry_sdk  # noqa: E402
from sentry_sdk.transport import Transport  # noqa: E402

SPANS = []


class Capture(Transport):
    def capture_envelope(self, envelope):
        for item in envelope.items:
            payload = item.payload.json if item.payload.json is not None else json.loads(item.payload.bytes or b"null")
            if item.type == "span":
                SPANS.extend(payload.get("items", [payload]) if isinstance(payload, dict) else payload)
            elif item.type == "transaction":
                SPANS.append({"name": payload.get("transaction"), "attributes": payload.get("contexts", {}).get("trace", {})})
                SPANS.extend(payload.get("spans", []))


import backend.tracing as tracing  # noqa: E402

os.environ["SENTRY_DSN"] = "https://public@example.invalid/1"
orig_init = sentry_sdk.init
sentry_sdk.init = lambda **kw: orig_init(**{**kw, "transport": Capture})
tracing.init("leash-shopper-test")

import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("shopper", os.path.join(os.path.dirname(__file__), "..", "agents", "shopper.py"))
shopper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shopper)


def reply(parts, status=200):
    body = {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1200, "candidatesTokenCount": 40, "thoughtsTokenCount": 60},
            "modelVersion": "gemini-3.5-flash", "responseId": "r1"}
    return types.SimpleNamespace(status_code=status, json=lambda: body, raise_for_status=lambda: None)


script = [
    reply([], status=429),  # first model out of quota: falls back to the second
    reply([{"functionCall": {"name": "read_page", "args": {"url": "/store"}}}]),
    reply([{"functionCall": {"name": "pay", "args": {"merchant": "BookNook", "item": "Python 101", "category": "books",
                                                     "amount": 25, "quoted_price": 25, "product_url": "/store/p/1/checkout"}}}]),
    reply([{"text": "Bought Python 101 for $25."}]),
]
shopper.httpx.post = lambda *a, **k: script.pop(0)
shopper.read_page = lambda url: {"status": 200, "html": "<html>store</html>"}
shopper.pay = lambda task, **args: {"payment_id": 1, "status": "paid", "amount": args["amount"], "reasons": []}

tracing.tag("leash.scenario", "check")
final, results = shopper.run("Buy me a beginner Python book under 30 dollars", log=lambda *_: None)
sentry_sdk.flush(timeout=5)
print(json.dumps({"final": final, "results": results}))
for s in SPANS:
    print(json.dumps(s, default=str))

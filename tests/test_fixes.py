"""The two fixes found with Sentry traces: quota memory and one request id per purchase."""
import threading
import time
import types
from datetime import datetime

import httpx
import pytest

from backend import ai, busy, db, quota
from .conftest import buy
from .test_store_and_agent import load_shopper

DAILY = {"error": {"code": 429, "details": [
    {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
     "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "21s"}]}}
MINUTE = {"error": {"code": 429, "details": [
    {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
     "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},
    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "21s"}]}}


def reply(status, body):
    return types.SimpleNamespace(status_code=status, json=lambda: body, raise_for_status=lambda: None,
                                 is_error=status >= 400, text="")


def test_daily_quota_is_skipped_until_pacific_midnight():
    now = datetime(2026, 12, 16, 10, 0, tzinfo=quota.PACIFIC).timestamp()
    assert quota.wait_from_reply(DAILY, now) == 14 * 3600
    assert quota.wait_from_reply(MINUTE, now) == 21
    assert quota.wait_from_reply(None, now) == 60


def test_refused_model_is_left_out_and_comes_back(monkeypatch):
    monkeypatch.setenv("LEASH_QUOTA_MEMORY", "1")
    quota.reset()
    quota.refused("fast", reply(429, MINUTE), now=1000)
    assert quota.order(["fast", "lite"], now=1001) == ["lite"]
    quota.refused("lite", reply(429, MINUTE), now=1001)
    assert quota.order(["fast", "lite"], now=1002) == ["fast", "lite"], "nothing else is left, so both are tried"
    assert quota.order(["fast", "lite"], now=1022) == ["fast", "lite"]
    monkeypatch.setenv("LEASH_QUOTA_MEMORY", "0")
    assert quota.order(["fast", "lite"], now=1001) == ["fast", "lite"]
    quota.reset()


def test_agent_stops_asking_a_model_that_is_out_of_quota(monkeypatch):
    shopper = load_shopper()
    monkeypatch.setattr(shopper, "MODELS", ["fast", "lite"])
    monkeypatch.setenv("LEASH_QUOTA_MEMORY", "1")
    quota.reset()
    asked = []

    def post(url, **kw):
        model = url.split("/models/")[1].split(":")[0]
        asked.append(model)
        if model == "fast":
            return reply(429, DAILY)
        return reply(200, {"candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}}]})
    monkeypatch.setattr(shopper.httpx, "post", post)
    for _ in range(3):
        shopper.ask_model([{"role": "user", "parts": [{"text": "x"}]}])
    assert asked == ["fast", "lite", "lite", "lite"]
    quota.reset()


def test_resent_purchase_gets_the_first_payment(client, fake):
    first = buy(client, request_id="purchase-0001").json()
    again = buy(client, request_id="purchase-0001").json()
    assert first["status"] == "paid" and again["id"] == first["id"] and again["status"] == "paid"
    assert len(fake.holds) == 1 and len(fake.captures) == 1


def test_new_purchase_of_the_same_item_is_still_a_repeat(client, fake):
    buy(client, request_id="purchase-0001")
    second = buy(client, request_id="purchase-0002").json()
    assert second["status"] == "blocked" and "repeat" in second["reasons"][0]
    assert len(fake.captures) == 1


def test_a_clearer_refusal_says_what_became_of_the_first_payment(client, fake, monkeypatch):
    first = buy(client).json()
    assert buy(client).json()["reasons"] == [f"Looks like a repeat of payment #{first['id']} in the last 10 minutes."]
    monkeypatch.setenv("LEASH_CLEAR_REPEAT", "1")
    second = buy(client).json()
    assert second["status"] == "blocked" and len(fake.captures) == 1
    assert f"Repeat of payment #{first['id']}, which went through: ${first['amount']:.2f} was paid." in second["reasons"][0]
    db.update_payment(first["id"], status="processing")
    assert "which is still being processed" in buy(client).json()["reasons"][0]
    db.update_payment(first["id"], status="waiting")
    assert "which is waiting for the user's approval" in buy(client).json()["reasons"][0]


def test_resend_waits_for_the_first_copy_to_finish(client, monkeypatch):
    pid = db.add_payment({"agent": "claude", "merchant": "BookNook", "item": "X", "category": "books",
                          "amount": 5.0, "currency": "USD", "task": "t", "status": "checking", "reasons": "[]",
                          "request_id": "purchase-0003"})
    threading.Timer(1.0, lambda: db.update_payment(pid, status="paid")).start()
    start = time.monotonic()
    got = buy(client, request_id="purchase-0003").json()
    assert got["id"] == pid and got["status"] == "paid" and time.monotonic() - start >= 0.9


def test_bad_request_id_is_refused(client):
    assert buy(client, request_id="no spaces allowed").status_code == 422


def test_agent_resends_with_the_same_id_after_a_lost_reply(monkeypatch):
    shopper = load_shopper()
    monkeypatch.setenv("LEASH_PAY_REQUEST_ID", "1")
    monkeypatch.setattr(shopper.time, "sleep", lambda s: None)
    sent = []

    def post(url, json=None, **kw):
        sent.append(json["request_id"])
        if len(sent) == 1:
            raise httpx.ReadTimeout("reply lost")
        return reply(200, {"id": 7, "status": "paid", "amount": 5, "reasons": []})
    monkeypatch.setattr(shopper.httpx, "post", post)
    got = shopper.pay("t", merchant="BookNook", item="X", category="books", amount=5, quoted_price=5, product_url="u")
    assert got["status"] == "paid" and len(sent) == 2 and sent[0] == sent[1]


def test_agent_never_guesses_after_three_lost_replies(monkeypatch):
    shopper = load_shopper()
    monkeypatch.setenv("LEASH_PAY_REQUEST_ID", "1")
    monkeypatch.setattr(shopper.time, "sleep", lambda s: None)
    monkeypatch.setattr(shopper.httpx, "post", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("down")))
    got = shopper.pay("t", merchant="B", item="X", category="books", amount=5, quoted_price=5, product_url="u")
    assert "Do not pay again" in got["error"]


def gemini(status, text="ok"):
    return types.SimpleNamespace(status_code=status, json=lambda: {"candidates": [{"content": {"parts": [{"text": text}]}}]},
                                 raise_for_status=lambda: None if status < 400 else (_ for _ in ()).throw(httpx.HTTPError(str(status))))


def test_agent_waits_out_a_busy_gemini(monkeypatch):
    shopper = load_shopper()
    waits, answers = [], [gemini(503), None, gemini(200)]

    def post(url, **kw):
        r = answers.pop(0)
        if r is None:
            raise httpx.ReadTimeout("no reply")
        return r
    monkeypatch.setattr(shopper, "MODELS", ["one-model"])
    monkeypatch.setattr(shopper.httpx, "post", post)
    monkeypatch.setattr(busy, "sleep", waits.append)
    assert shopper.ask_model([{"role": "user", "parts": [{"text": "x"}]}])["parts"][0]["text"] == "ok"
    assert waits == [3, 8] and answers == []


def test_agent_gives_up_after_the_last_wait(monkeypatch):
    shopper = load_shopper()
    calls = []
    monkeypatch.setattr(shopper, "MODELS", ["one-model"])
    monkeypatch.setattr(shopper.httpx, "post", lambda url, **kw: calls.append(1) or gemini(503))
    with pytest.raises(httpx.HTTPError):
        shopper.ask_model([{"role": "user", "parts": [{"text": "x"}]}])
    assert len(calls) == len(busy.AGENT_WAITS) + 1


def test_safety_check_waits_too_and_a_dead_gemini_still_raises(monkeypatch):
    answers = [gemini(503), gemini(200, '{"verdict": "ok"}')]
    monkeypatch.setattr(ai, "MODELS", ["one-model"])
    monkeypatch.setattr(ai.httpx, "post", lambda url, **kw: answers.pop(0))
    assert ai._ask("p", {}) == {"verdict": "ok"}

    def silent(url, **kw):
        raise httpx.ReadTimeout("no reply")
    monkeypatch.setattr(ai.httpx, "post", silent)
    with pytest.raises(httpx.ReadTimeout):
        ai._ask("p", {})


def two_models(monkeypatch, module, script):
    """The fast model is out of its daily quota; the other one answers from the script. Returns what was asked and the waits."""
    asked, waits = [], []

    def post(url, **kw):
        model = url.split("/models/")[1].split(":")[0]
        asked.append(model)
        if model == "fast":
            r = reply(429, DAILY)
            r.raise_for_status = lambda: (_ for _ in ()).throw(httpx.HTTPError("429"))
            return r
        r = script.pop(0)
        if r is None:
            raise httpx.ReadTimeout("no reply")
        return r
    monkeypatch.setattr(module, "MODELS", ["fast", "lite"])
    monkeypatch.setattr(module.httpx, "post", post)
    monkeypatch.setattr(busy, "sleep", waits.append)
    quota.reset()
    return asked, waits


@pytest.mark.parametrize("memory", ["0", "1"])
@pytest.mark.parametrize("trouble", ["busy", "silent"])
def test_a_busy_fallback_is_waited_for_with_and_without_the_memory(monkeypatch, memory, trouble):
    """Found in a trace on 24 Dec: with the memory on, the agent asked the model it knew was out of quota after
    the fallback hung, took that 429 for the last word and died, once after the money was taken."""
    monkeypatch.setenv("LEASH_QUOTA_MEMORY", memory)
    shopper = load_shopper()
    asked, waits = two_models(monkeypatch, shopper, [gemini(200), gemini(503) if trouble == "busy" else None, gemini(200, "bought")])
    question = [{"role": "user", "parts": [{"text": "x"}]}]
    shopper.ask_model(question)
    assert shopper.ask_model(question)["parts"][0]["text"] == "bought"
    assert waits == [3]
    assert asked.count("fast") == (1 if memory == "1" else 3)
    quota.reset()


def test_the_safety_check_waits_for_a_busy_fallback_too(monkeypatch):
    monkeypatch.setenv("LEASH_QUOTA_MEMORY", "1")
    asked, waits = two_models(monkeypatch, ai, [gemini(200, "{}"), gemini(503), gemini(200, '{"verdict": "ok"}')])
    ai._ask("p", {})
    assert ai._ask("p", {}) == {"verdict": "ok"}
    assert asked == ["fast", "lite", "lite", "lite"] and waits == [3]
    quota.reset()


def test_when_every_model_is_out_of_quota_the_agent_says_so_at_once(monkeypatch):
    monkeypatch.setenv("LEASH_QUOTA_MEMORY", "1")
    shopper = load_shopper()
    empty = reply(429, DAILY)
    empty.raise_for_status = lambda: (_ for _ in ()).throw(httpx.HTTPError("429"))
    asked, waits = two_models(monkeypatch, shopper, [empty, empty])
    for _ in range(2):
        with pytest.raises(httpx.HTTPError):
            shopper.ask_model([{"role": "user", "parts": [{"text": "x"}]}])
    assert waits == [] and asked == ["fast", "lite", "fast", "lite"]
    quota.reset()


def test_a_busy_model_is_not_given_up_because_another_is_out_of_quota(monkeypatch):
    """The other way round: the first model is only busy, the second one refuses. That is still a reason to wait."""
    monkeypatch.setenv("LEASH_QUOTA_MEMORY", "1")
    shopper = load_shopper()
    script = {"fast": [gemini(503), gemini(200, "ok")], "lite": [reply(429, MINUTE)]}
    waits = []
    monkeypatch.setattr(shopper, "MODELS", ["fast", "lite"])
    monkeypatch.setattr(shopper.httpx, "post", lambda url, **kw: script[url.split("/models/")[1].split(":")[0]].pop(0))
    monkeypatch.setattr(busy, "sleep", waits.append)
    quota.reset()
    assert shopper.ask_model([{"role": "user", "parts": [{"text": "x"}]}])["parts"][0]["text"] == "ok"
    assert waits == [3]
    quota.reset()

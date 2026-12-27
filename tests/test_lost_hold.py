"""PayPal places a hold, but its reply never reaches Leash. Found by ravi07 in the comments on the write-up."""
from backend import db, main

from .conftest import buy
from .test_webhooks_and_refunds import event, send, signed  # noqa: F401

RELEASED = "PayPal had placed a hold for this payment, so Leash released it."
NOT_CONFIRMED = "PayPal did not confirm the hold, so nothing was paid."


def hold_placed(ref, auth_id="auth-1", order_id="order-1", event_id="WH-HOLD-1"):
    return event("PAYMENT.AUTHORIZATION.CREATED", {
        "id": auth_id, "status": "CREATED", "custom_id": ref,
        "supplementary_data": {"related_ids": {"order_id": order_id}}}, event_id)


def lose_the_reply(client, fake):
    fake.fail.add("hold reply")
    p = buy(client).json()
    assert p["status"] == "blocked" and p["reasons"] == [NOT_CONFIRMED]
    assert fake.holds and not fake.voids  # The money is on hold, and nobody has released it
    return p


def test_each_hold_carries_its_own_reference(client, fake):
    first, second = buy(client).json(), buy(client, item="Another book").json()
    assert fake.refs == [first["paypal_ref"], second["paypal_ref"]]
    assert first["paypal_ref"] != second["paypal_ref"] and len(first["paypal_ref"]) == 32


def test_event_after_a_lost_reply_releases_the_hold(client, fake, signed):  # noqa: F811
    p = lose_the_reply(client, fake)
    send(client, hold_placed(p["paypal_ref"]))
    after = db.payment(p["id"])
    assert fake.voids == ["auth-1"]
    assert after["status"] == "blocked" and after["reasons"] == [NOT_CONFIRMED, RELEASED]
    assert (after["order_id"], after["authorization_id"]) == ("order-1", "auth-1")
    assert fake.captures == []


def test_event_before_the_failed_reply_releases_the_hold_once(client, fake, signed):  # noqa: F811
    fake.on_hold = lambda order_id, auth_id, ref: send(client, hold_placed(ref, auth_id, order_id))
    fake.fail.add("hold reply")
    p = buy(client).json()
    assert p["status"] == "blocked" and p["reasons"] == [NOT_CONFIRMED, RELEASED]
    assert fake.voids == ["auth-1"]


def test_same_event_twice_releases_once(client, fake, signed):  # noqa: F811
    p = lose_the_reply(client, fake)
    for event_id in ("WH-HOLD-1", "WH-HOLD-1", "WH-HOLD-2"):
        send(client, hold_placed(p["paypal_ref"], event_id=event_id))
    assert fake.voids == ["auth-1"]


def test_normal_payment_is_not_released_by_its_own_event(client, fake, signed):  # noqa: F811
    fake.on_hold = lambda order_id, auth_id, ref: send(client, hold_placed(ref, auth_id, order_id))
    p = buy(client).json()
    send(client, hold_placed(p["paypal_ref"], event_id="WH-HOLD-2"))
    assert db.payment(p["id"])["status"] == "paid" and fake.voids == []


def test_waiting_payment_keeps_its_hold(client, fake, signed):  # noqa: F811
    p = buy(client, amount=64.0, quoted_price=64.0).json()
    send(client, hold_placed(p["paypal_ref"]))
    assert db.payment(p["id"])["status"] == "waiting" and fake.voids == []


def test_failed_release_is_told_to_the_user(client, fake, signed):  # noqa: F811
    p = lose_the_reply(client, fake)
    fake.fail.add("void")
    send(client, hold_placed(p["paypal_ref"]))
    assert "did not confirm the hold was released" in db.payment(p["id"])["reasons"][-1]


def test_unknown_reference_changes_nothing(client, fake, signed):  # noqa: F811
    p = lose_the_reply(client, fake)
    send(client, hold_placed("someone-else"))
    send(client, hold_placed(None, event_id="WH-HOLD-2"))
    assert fake.voids == [] and db.payment(p["id"])["authorization_id"] is None


def stopped_during_the_hold(client, fake):
    """The server died after PayPal placed the hold and before Leash saved it: the row is still "checking"."""
    p = lose_the_reply(client, fake)
    db.update_payment(p["id"], status="checking", reasons="[]", created_at=db._now(30))
    return p["id"]


def test_crash_then_event_then_cleanup(client, fake, signed):  # noqa: F811
    pid = stopped_during_the_hold(client, fake)
    assert db.payment(pid)["status"] == "checking"
    send(client, hold_placed(fake.refs[0]))
    assert fake.voids == []  # Still being checked, as far as Leash knows
    main.clear_stuck_payments()
    assert db.payment(pid)["status"] == "blocked" and fake.voids == ["auth-1"]


def test_crash_then_cleanup_then_event(client, fake, signed):  # noqa: F811
    pid = stopped_during_the_hold(client, fake)
    main.clear_stuck_payments()
    assert db.payment(pid)["status"] == "blocked" and fake.voids == []
    send(client, hold_placed(fake.refs[0]))
    assert fake.voids == ["auth-1"] and db.payment(pid)["reasons"][-1] == RELEASED

"""The server stops between "this hold must go" and PayPal's void. Found by ravi07 in the comments on the write-up."""
import pytest

from backend import db, main, webhooks

from .test_lost_hold import NOT_CONFIRMED, RELEASED, hold_placed, lose_the_reply, stopped_during_the_hold
from .test_webhooks_and_refunds import send, signed  # noqa: F401

RELEASED_LATER = "The hold PayPal had placed is released now."


class ServerStopped(BaseException):
    """Not an Exception, so no "except Exception" in Leash can catch it. A real stop is not caught either."""


def stops(*args):
    raise ServerStopped


def time_passes(pid):
    db.update_payment(pid, release_due=db._now(30))


def stopped_before_the_void(client, fake):
    """PayPal's event was saved on the payment, then the server stopped before the void."""
    p = lose_the_reply(client, fake)
    with pytest.raises(ServerStopped):
        webhooks.handle(hold_placed(p["paypal_ref"]), stops)
    assert db.payment(p["id"])["authorization_id"] == "auth-1" and fake.voids == []
    return p["id"]


def test_event_is_done_only_after_its_work(client, fake, signed, monkeypatch):  # noqa: F811
    p = lose_the_reply(client, fake)
    with monkeypatch.context() as m:
        m.setattr(webhooks, "_apply", stops)
        with pytest.raises(ServerStopped):
            webhooks.handle(hold_placed(p["paypal_ref"]), main.release)
    assert fake.voids == []
    send(client, hold_placed(p["paypal_ref"]))  # PayPal got no answer, so it sends the same event again
    assert fake.voids == ["auth-1"]
    assert db.payment(p["id"])["reasons"] == [NOT_CONFIRMED, RELEASED]


def test_stop_before_the_void_is_finished_by_the_cleanup(user, fake, signed):  # noqa: F811
    pid = stopped_before_the_void(user, fake)
    send(user, hold_placed(fake.refs[0]))
    time_passes(pid)
    for _ in range(2):
        user.get("/payments")
    assert fake.voids == ["auth-1"]
    assert db.payment(pid)["reasons"] == [NOT_CONFIRMED, RELEASED_LATER]


def test_any_later_event_finishes_it_too(client, fake, signed):  # noqa: F811
    time_passes(stopped_before_the_void(client, fake))
    send(client, hold_placed("someone-else", "auth-9", "order-9", "WH-OTHER"))
    assert fake.voids == ["auth-1"]


def test_stop_in_the_cleanup_of_a_stuck_payment(client, fake, signed, monkeypatch):  # noqa: F811
    pid = stopped_during_the_hold(client, fake)
    send(client, hold_placed(fake.refs[0]))
    with monkeypatch.context() as m:
        m.setattr(main, "release", stops)
        with pytest.raises(ServerStopped):
            main.clear_stuck_payments()
    assert db.payment(pid)["status"] == "blocked" and fake.voids == []
    time_passes(pid)
    main.clear_stuck_payments()
    assert fake.voids == ["auth-1"]


def test_stop_after_the_void_does_not_void_twice(client, fake, signed):  # noqa: F811
    pid = stopped_before_the_void(client, fake)
    fake.states["auth-1"] = "VOIDED"
    time_passes(pid)
    main.clear_stuck_payments()
    assert fake.voids == [] and db.payment(pid)["release_due"] is None
    assert db.payment(pid)["reasons"][-1] == RELEASED_LATER


def test_a_release_still_running_is_left_alone(client, fake, signed):  # noqa: F811
    pid = stopped_before_the_void(client, fake)
    main.clear_stuck_payments()
    assert fake.voids == [] and db.payment(pid)["release_due"]


def test_failed_void_is_tried_again(client, fake, signed):  # noqa: F811
    p = lose_the_reply(client, fake)
    fake.fail.add("void")
    send(client, hold_placed(p["paypal_ref"]))
    time_passes(p["id"])
    main.clear_stuck_payments()
    assert fake.voids == [] and len(db.payment(p["id"])["reasons"]) == 2  # Still failing: the user is told once
    fake.fail.clear()
    main.clear_stuck_payments()
    assert fake.voids == []  # Not on every page load
    time_passes(p["id"])
    main.clear_stuck_payments()
    assert fake.voids == ["auth-1"] and db.payment(p["id"])["reasons"][-1] == RELEASED_LATER


def test_paypal_out_of_reach_changes_nothing(client, fake, signed):  # noqa: F811
    pid = stopped_before_the_void(client, fake)
    fake.fail.add("hold_state")
    time_passes(pid)
    main.clear_stuck_payments()
    assert fake.voids == [] and db.payment(pid)["release_due"]


def test_a_taken_payment_is_never_voided(client, fake, signed):  # noqa: F811
    pid = stopped_before_the_void(client, fake)
    fake.states["auth-1"] = "CAPTURED"
    time_passes(pid)
    main.clear_stuck_payments()
    assert fake.voids == [] and db.payment(pid)["release_due"] is None
    assert RELEASED_LATER not in db.payment(pid)["reasons"]


def test_normal_payments_leave_nothing_to_release(client, fake, signed):  # noqa: F811
    from .conftest import buy
    for p in (buy(client).json(), buy(client, amount=64.0, quoted_price=64.0).json(), buy(client, category="games").json()):
        assert db.payment(p["id"])["release_due"] is None

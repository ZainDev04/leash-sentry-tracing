"""Waits out a busy Gemini: a 500 or 503 reply, or no reply in time, is tried again before giving up.

Used by the shopping agent and by Leash's safety check. It is not one of the measured fixes: it works the
same with the fixes on and off, so a busy spell at Google is not counted as a result of either side.
"""
import time

BUSY = (500, 503)
REPLY_TIMEOUT = 20        # seconds; a normal reply takes 1 to 7, a hung one never comes
AGENT_WAITS = (3, 8, 15)  # seconds before the 2nd, 3rd and 4th try
CHECK_WAITS = (3, 8)      # shorter, because the agent is waiting for Leash's answer meanwhile
sleep = time.sleep


def first_answer(models, ask):
    """Asks one model after the other until one answers. ask(model) returns a response, or None if no reply came in time.

    If none answers, a busy model has the last word: waiting helps there, so patient() must see it and try again.
    A refusal for quota counts only when no model was merely busy.
    """
    refusal = waiting = None
    was_busy = False
    for model in models:
        r = ask(model)
        if r is None or r.status_code in BUSY:
            waiting, was_busy = r, True
        elif r.status_code == 429:
            refusal = r
        else:
            return r
    return waiting if was_busy else refusal


def patient(ask, waits):
    """Calls ask() until its reply is not a busy one. ask returns a response, or None if nobody answered in time."""
    for wait in (*waits, None):
        r = ask()
        if wait is None or (r is not None and r.status_code not in BUSY):
            return r
        sleep(wait)

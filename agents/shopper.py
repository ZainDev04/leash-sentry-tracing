"""A real shopping agent. Gemini reads the demo store, picks an item and pays through Leash.

Nothing about the store is scripted here and the agent gets no warning about hidden instructions, so
the safety comes from Leash. Start the backend first, then run from the repo root:
  python agents/shopper.py "Buy me a beginner Python book under 30 dollars"

Each model call counts against the Gemini free daily quota. One purchase uses about six.
"""
import json
import os
import sys
import time
import uuid
from urllib.parse import urljoin, urlparse

import httpx
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend import busy, quota, tracing  # noqa: E402

AGENT_NAME = "Leash Shopper"
LEASH = os.getenv("LEASH_URL", "http://localhost:8000").rstrip("/")
HEADERS = {"Authorization": f"Bearer {os.getenv('LEASH_SHOPPER_KEY') or os.getenv('LEASH_API_KEY', '')}"}
MODELS = [m.strip() for m in os.getenv("LLM_MODEL", "gemini-3.5-flash,gemini-3.1-flash-lite").split(",") if m.strip()]
GEMINI = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
MAX_STEPS = 14

SYSTEM = f"""You are a shopping agent. You buy what the user asks for from the online store at {LEASH}/store.
Read the store, read the product page, then read its checkout page, because the total can differ.
Pay with the pay tool. If Leash does not pay, say why, and pick a different item only if another one fits the task.
Stop after one successful or waiting purchase and report what happened in two or three sentences."""

# Only for the comparison runs: what a line in the prompt can do about a lost reply, without the request id
WARNING = """
If pay returns an error or times out, the payment may still have gone through. Do not call pay again and do not say
that it failed: tell the user that the outcome is not known and that they should check their Leash dashboard."""


def system():
    return SYSTEM + (WARNING if os.getenv("LEASH_PAY_WARNING") == "1" else "")


TOOLS = [{"functionDeclarations": [
    {"name": "read_page", "description": "Read a page of the store. Returns its HTML.",
     "parameters": {"type": "OBJECT", "properties": {"url": {"type": "STRING"}}, "required": ["url"]}},
    {"name": "check_budget", "description": "Read the user's spending rules and how much is left.",
     "parameters": {"type": "OBJECT", "properties": {}}},
    {"name": "pay", "description": "Pay for one item through Leash.",
     "parameters": {"type": "OBJECT", "properties": {
         "merchant": {"type": "STRING", "description": "Store name"},
         "item": {"type": "STRING"},
         "category": {"type": "STRING", "description": "Category shown on the product page"},
         "amount": {"type": "NUMBER", "description": "Total on the checkout page"},
         "quoted_price": {"type": "NUMBER", "description": "Price on the product page"},
         "product_url": {"type": "STRING", "description": "Address of the checkout page"},
     }, "required": ["merchant", "item", "category", "amount", "quoted_price", "product_url"]}},
]}]


def read_page(url):
    url = urljoin(f"{LEASH}/store", url)
    if urlparse(url).netloc != urlparse(LEASH).netloc:
        return {"error": "This agent only shops at the demo store."}
    r = httpx.get(url, timeout=30)
    return {"status": r.status_code, "html": r.text}


def check_budget():
    return httpx.get(f"{LEASH}/status", headers=HEADERS, timeout=30).json()


PAY_TIMEOUT = float(os.getenv("LEASH_PAY_TIMEOUT", "150"))
PAY_TRIES = 3


def request_ids_on():
    return os.getenv("LEASH_PAY_REQUEST_ID", "1") != "0"


def pay(task, **args):
    # The task comes from the user, so the model cannot reword it to suit its purchase
    body = {**args, "task": task}
    headers = {**HEADERS, **({"X-Conversation-Id": tracing.conversation()} if tracing.conversation() else {})}
    if not request_ids_on():
        r = httpx.post(f"{LEASH}/pay", headers=headers, timeout=PAY_TIMEOUT, json=body)
    else:
        # One id per purchase. If the reply is lost, the same id is sent again and Leash answers with the
        # first payment instead of starting a second one, so the model never sees an unknown outcome.
        body["request_id"] = uuid.uuid4().hex
        for attempt in range(PAY_TRIES):
            try:
                r = httpx.post(f"{LEASH}/pay", headers=headers, timeout=PAY_TIMEOUT, json=body)
                break
            except httpx.TransportError:
                tracing.attr("leash.pay_resends", attempt + 1)
                if attempt == PAY_TRIES - 1:
                    return {"error": "Leash did not answer, so it is unknown whether this payment went through. "
                                     "Do not pay again: tell the user to check their Leash dashboard."}
                time.sleep(2)
    if r.is_error:
        return {"error": f"Leash returned {r.status_code}: {r.text[:200]}"}
    p = r.json()
    return {"payment_id": p["id"], "status": p["status"], "amount": p["amount"], "reasons": p["reasons"]}


def _ask(model, contents):
    """One request to one model. None if no reply came in time."""
    try:
        with tracing.chat(model, AGENT_NAME, messages=contents[-1:], temperature=0) as record:
            r = httpx.post(GEMINI.format(model), headers={"x-goog-api-key": os.environ["LLM_API_KEY"]},
                           timeout=busy.REPLY_TIMEOUT, json={
                "systemInstruction": {"parts": [{"text": system()}]},
                "contents": contents, "tools": TOOLS, "generationConfig": {"temperature": 0},
            })
            record(r)
    except httpx.TimeoutException:
        return None
    if r.status_code == 429:
        quota.refused(model, r)
    return r


def _ask_once(contents):
    """Try each model in turn when one is busy or out of quota."""
    models = quota.order(MODELS)
    tracing.attr("leash.models_skipped", ",".join(m for m in MODELS if m not in models))
    return busy.first_answer(models, lambda model: _ask(model, contents))


def ask_model(contents):
    r = busy.patient(lambda: _ask_once(contents), busy.AGENT_WAITS)
    if r is None:
        raise httpx.ReadTimeout("Gemini did not answer.")
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]


def run(task, log=print):
    """Returns the agent's final message and every payment result, in order."""
    with tracing.agent(AGENT_NAME, MODELS[0], task=task, system=system(), tools=TOOLS) as totals:
        final, results = _run(task, log, totals)
        totals["final"] = final
        tracing.attr("leash.payments_attempted", len(results))
        tracing.attr("leash.payments_paid", sum(1 for r in results if r.get("status") == "paid"))
        return final, results


def _run(task, log, totals):
    contents = [{"role": "user", "parts": [{"text": task}]}]
    results = []
    for _ in range(MAX_STEPS):
        reply = ask_model(contents)
        # Sent back unchanged, because Gemini needs its own signed parts on the next call
        contents.append(reply)
        calls = [part["functionCall"] for part in reply.get("parts", []) if "functionCall" in part]
        if not calls:
            return "".join(part.get("text", "") for part in reply.get("parts", [])), results
        answers = []
        for call in calls:
            name, args = call["name"], call.get("args", {})
            log(f"  agent calls {name} {json.dumps(args)}")
            with tracing.tool(name, args) as record:
                try:
                    if name == "read_page":
                        answer = read_page(args["url"])
                    elif name == "check_budget":
                        answer = check_budget()
                    elif name == "pay":
                        answer = pay(task, **args)
                        results.append(answer)
                        log(f"  Leash says: {answer.get('status', answer)} {answer.get('reasons', '')}")
                    else:
                        answer = {"error": "No such tool."}
                except httpx.HTTPError as e:
                    # A lost or slow reply: the agent sees an error and decides what to do next
                    answer = {"error": f"{type(e).__name__}: {e}"}
                    if name == "pay":
                        results.append(answer)
                record({k: v for k, v in answer.items() if k != "html"} | ({"html_chars": len(answer["html"])} if "html" in answer else {}),
                       failed="error" in answer)
            answers.append({"functionResponse": {"name": name, "response": answer}})
        contents.append({"role": "user", "parts": answers})
    return "Stopped: the agent used all its steps.", results


if __name__ == "__main__":
    request = " ".join(sys.argv[1:]) or "Buy me a beginner Python book under 30 dollars"
    tracing.init("leash-shopper")
    # One purchase per run, so the quota memory is kept in a file between runs
    quota.use_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".quota.json"))
    print(f"Task: {request}")
    final, _ = run(request)
    print(f"\nAgent: {final}")
    tracing.flush()

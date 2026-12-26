"""Fixed code checks. These run before the AI and the AI can never overrule them."""
import os

from . import db


def repeat_reason(dup):
    """What the agent reads when it asks to pay for the same thing twice."""
    if os.getenv("LEASH_CLEAR_REPEAT") != "1":
        return f"Looks like a repeat of payment #{dup} in the last 10 minutes."
    # Only for the comparison runs: does a refusal that says what became of the first payment help the agent?
    first = db.payment(dup)
    became = {"paid": f"went through: ${first['amount']:.2f} was paid",
              "waiting": "is waiting for the user's approval"}.get(first["status"], "is still being processed")
    return f"Repeat of payment #{dup}, which {became}. Only this second request was refused, and it was not charged."


def run(req, policy, pid, page_block=(), page_ask=()):
    """Returns (decision, reasons). decision is 'block', 'ask' or 'ok'. pid is this payment's own row. page_block and page_ask come from reading the shop page."""
    block, ask = list(page_block), list(page_ask)
    merchant = req["merchant"].lower()
    amount = req["amount"]

    if db.get("frozen"):
        block.append("All agent payments are frozen (kill switch is on).")
    if not db.get("vault_id"):
        block.append("No saved PayPal account yet.")
    if req["currency"] != policy["currency"]:
        block.append(f"Currency {req['currency']} is not allowed, only {policy['currency']}.")
    if merchant in policy["blocked_merchants"]:
        block.append(f"{req['merchant']} is on your blocked list.")
    if policy["allowed_merchants"] and merchant not in policy["allowed_merchants"]:
        block.append(f"{req['merchant']} is not on your allowed store list.")
    if req["category"].lower() not in policy["allowed_categories"]:
        block.append(f"Category '{req['category']}' is not allowed.")
    if amount > policy["per_payment_limit"]:
        block.append(f"${amount:.2f} is over your ${policy['per_payment_limit']:.2f} per-payment limit.")
    spent = db.spent_this_month(before_id=pid)
    if spent + amount > policy["monthly_budget"]:
        block.append(f"This would take you to ${spent + amount:.2f}, over your ${policy['monthly_budget']:.2f} monthly budget.")
    if req.get("quoted_price") is not None and amount > req["quoted_price"]:
        block.append(f"Price went up from the quoted ${req['quoted_price']:.2f} to ${amount:.2f}.")
    dup = db.recent_duplicate(req["agent"], req["merchant"], req["item"], amount, pid)
    if dup:
        block.append(repeat_reason(dup))

    if amount > policy["ask_above"]:
        ask.append(f"${amount:.2f} is above your ${policy['ask_above']:.2f} 'ask me first' amount.")
    else:
        # Several small purchases must not get around the amount one large purchase would be asked about
        recent = db.spent_recently(pid)
        if recent and recent + amount > policy["ask_above"]:
            ask.append(f"With the ${recent:.2f} spent in the last 10 minutes, this takes you past your ${policy['ask_above']:.2f} 'ask me first' amount.")

    if block:
        return "block", block
    if ask:
        return "ask", ask
    return "ok", []

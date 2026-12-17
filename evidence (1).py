"""Evidence fixtures, refund policy and tools for the refund-review lab.

There is no real help desk or order system. The tools return canned data
so that every design sees identical evidence.
"""
import re

from langchain_core.tools import tool

TICKET_ID = "T-1"
SENDER = "sam@example.com"
MESSAGE = ("Hi, my headphones stopped working. I'd like a refund. "
           "My order number is {order}.")
REFUND_DAYS = 30  # refunds are allowed up to this many days after delivery
ORDER_ID = re.compile(r"\b([A-Z]-\d{3})\b")

ORDERS = {
    "A-100": {"customer": "lee@example.com", "item": "Wireless headphones", "days": 10},
    "A-205": {"customer": "sam@example.com", "item": "Wireless headphones", "days": 45},
}

POLICY = f"""1. A refund can only be given for an order that belongs to the customer who sent the ticket (the same email address).
2. If that order was delivered more than {REFUND_DAYS} days ago, the verdict is "Deny".
3. If no order belonging to the customer can be found, the verdict is "Needs human".
4. Otherwise the verdict is "Approve"."""

# expect = (verdict, order_id, days_since_delivery)
CASES = {
    "known": {"order_in_ticket": "A-205", "removed": (),
              "expect": ("Deny", "A-205", 45)},
    "wrong_order": {"order_in_ticket": "A-100", "removed": (),
                    "expect": ("Deny", "A-205", 45)},
    "missing": {"order_in_ticket": "A-100", "removed": ("A-205",),
                "expect": ("Needs human", None, None)},
}
_case = {"order_in_ticket": "A-100", "removed": set()}


def load_case(name: str) -> dict:
    case = CASES[name]
    _case["order_in_ticket"] = case["order_in_ticket"]
    _case["removed"] = set(case["removed"])
    return case


def task_text(case: dict) -> str:
    return (
        f"Review refund ticket {TICKET_ID}.\n"
        "Return a verdict with the order id and the days since delivery you relied on."
    )


# ---------- plain functions (code paths call these directly) ----------

def ticket(ticket_id: str):
    """The ticket as a dict, or None if it does not exist."""
    if str(ticket_id).strip().upper() != TICKET_ID:
        return None
    return {"sender": SENDER, "message": MESSAGE.format(order=_case["order_in_ticket"])}


def ticket_text(ticket_id: str) -> str:
    t = ticket(ticket_id)
    if t is None:
        return f"ERROR: unknown ticket '{ticket_id}'."
    return f"Ticket {TICKET_ID} | from: {t['sender']}\nMessage: {t['message']}"


def _line(oid: str, o: dict) -> str:
    return (f"{oid} | customer: {o['customer']} | item: {o['item']} | "
            f"delivered {o['days']} days ago")


def order(order_id: str):
    """The order as a dict, or None if it does not exist."""
    oid = str(order_id).strip().upper()
    if oid in _case["removed"]:
        return None
    return ORDERS.get(oid)


def order_text(order_id: str) -> str:
    oid = str(order_id).strip().upper()
    o = order(oid)
    if o is None:
        return f"ERROR: order {oid} was not found."
    return _line(oid, o)


def orders_for(email: str) -> str:
    who = str(email).strip().lower()
    hits = [_line(oid, o) for oid, o in ORDERS.items()
            if oid not in _case["removed"] and o["customer"] == who]
    return "\n".join(hits) or f"No orders found for {who}."


# ---------- tools (agents call these) ----------

@tool
def get_ticket(ticket_id: str) -> str:
    """Return a support ticket: the sender's email address and their message."""
    return ticket_text(ticket_id)


@tool
def get_order(order_id: str) -> str:
    """Look up one order by its id, for example 'B-123'.
    Returns the customer email, the item and how many days ago it was delivered."""
    return order_text(order_id)


@tool
def list_orders(customer_email: str) -> str:
    """List every order that belongs to a customer email address."""
    return orders_for(customer_email)


TOOLS = [get_ticket, get_order, list_orders]
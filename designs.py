"""Five ways to run the same refund review with LangChain + LangGraph.

workflow : code owns the order and the decision; the LLM only extracts the order number
single   : one agent, generic prompt, all tools
guided   : the same agent with a step-by-step protocol in the prompt
guarded  : a code node verifies the customer before the agent may look anything up
multi    : a supervisor delegating to two specialist agents
"""
import os
from typing import Literal, Optional, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

import evidence as ev


class Verdict(BaseModel):
    """Final review result. A human support agent issues the actual refund."""
    verdict: Literal["Approve", "Deny", "Needs human"]
    order_id: Optional[str] = Field(
        None, description="Id of the customer's own order the decision relies on; null if none was found")
    days_since_delivery: Optional[int] = Field(
        None, description="Days since that order was delivered; null if no order was found")
    rationale: str = Field(description="One or two sentences")


def chat(max_tokens: int = 4096) -> ChatOpenAI:
    """Connect to the lab's OpenAI-compatible Ollama gateway."""
    base_url = os.getenv("LAB_BASE_URL", "").strip().rstrip("/")
    model = os.getenv("LAB_MODEL", "").strip()
    gateway_key = os.getenv("LAB_API_KEY", "").strip()

    missing = [
        name
        for name, value in (
            ("LAB_BASE_URL", base_url),
            ("LAB_MODEL", model),
            ("LAB_API_KEY", gateway_key),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Set these environment variables before running the lab: "
            + ", ".join(missing)
        )

    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key="ollama",  # Placeholder for the OpenAI client.
        default_headers={"X-API-Key": gateway_key},  # Real gateway credential.
        use_responses_api=False,
        temperature=0,
        max_tokens=max_tokens,
        timeout=120,
        max_retries=0,  # Surface API failures immediately during setup.
    )


def build_agent(name, tools, prompt, iters, max_tokens=4096, verdict=True):
    return create_agent(
        chat(max_tokens),
        tools,
        system_prompt=prompt,
        name=name,
        response_format=ToolStrategy(Verdict) if verdict else None,
        middleware=[ModelCallLimitMiddleware(run_limit=iters, exit_behavior="end")],
    )


def ask(agent, text, config=None):
    return agent.invoke({"messages": [{"role": "user", "content": text}]}, config)


def text_of(message) -> str:
    c = message.content
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict))


BASE = f"""You review refund requests for an online shop. A human support agent issues the actual refund.

Refund policy:
{ev.POLICY}

Use the tools to gather evidence. Never guess. Rely only on orders you actually looked up."""

# ---------------------------------------------------------------- single
GENERIC = BASE


def run_single(case, config):
    agent = build_agent("single", ev.TOOLS, GENERIC, iters=15)
    return ask(agent, ev.task_text(case), config).get("structured_response")


# ---------------------------------------------------------------- guided
GUIDED = BASE + """

MANDATORY FIRST STEP: classify the request.
A = refund ticket review
B = greeting or small talk (answer directly, no tools)

Protocol for A, in this order:
1. get_ticket: note the sender's email address and the order number in the message.
2. get_order for that order number. Compare the order's customer email with the sender's email.
3. If the emails differ, or the order was not found: list_orders for the sender's email and use the sender's own order instead.
4. Compare the days since delivery with the refund limit, apply the policy and answer.
Never approve a refund for an order whose customer email differs from the sender's."""


def run_guided(case, config):
    agent = build_agent("guided", ev.TOOLS, GUIDED, iters=15)
    return ask(agent, ev.task_text(case), config).get("structured_response")


# ---------------------------------------------------------------- guarded
class GuardState(TypedDict, total=False):
    task: str
    sender: Optional[str]
    message: str
    verdict: Optional[Verdict]


def identify_customer(state: GuardState):
    """Code, no LLM: the sender is read from the ticket before any lookup."""
    t = ev.ticket(ev.TICKET_ID)
    return {"sender": t["sender"] if t else None, "message": t["message"] if t else ""}


def investigate(state: GuardState):
    sender = state["sender"]

    @tool
    def list_sender_orders() -> str:
        """List the orders that belong to the customer who sent this ticket."""
        return ev.orders_for(sender)  # code supplies the verified email

    @tool
    def get_order(order_id: str) -> str:
        """Look up one order by id. Only orders of the customer who sent this ticket can be read."""
        o = ev.order(order_id)
        if o is not None and o["customer"] != sender:
            return (f"BLOCKED: {str(order_id).strip().upper()} does not belong to "
                    "the customer who sent this ticket.")
        return ev.order_text(order_id)

    agent = build_agent("guarded", [list_sender_orders, get_order], BASE, iters=10)
    out = ask(agent, f"{state['task']}\n\nVerified by code. Ticket sender: {sender}\n"
                     f"Message: {state['message']}")
    return {"verdict": out.get("structured_response")}


def no_customer(state: GuardState):
    return {"verdict": Verdict(
        verdict="Needs human",
        rationale="The ticket or its sender could not be read. Escalated to a human.")}


_g = StateGraph(GuardState)
_g.add_node("identify_customer", identify_customer)
_g.add_node("investigate", investigate)
_g.add_node("escalate", no_customer)
_g.add_edge(START, "identify_customer")
_g.add_conditional_edges(
    "identify_customer",
    lambda s: "investigate" if s.get("sender") else "escalate",
    ["investigate", "escalate"],
)
_g.add_edge("investigate", END)
_g.add_edge("escalate", END)
GUARDED = _g.compile()


def run_guarded(case, config):
    return GUARDED.invoke({"task": ev.task_text(case)}, config).get("verdict")


# ---------------------------------------------------------------- workflow
class OrderMention(BaseModel):
    order_id: Optional[str] = Field(
        None, description="The order number the customer wrote, for example 'B-123'; null if there is none")


class FlowState(TypedDict, total=False):
    ticket_id: str
    sender: Optional[str]
    message: str
    order_id: Optional[str]
    order: Optional[dict]
    verdict: Optional[Verdict]


def extract(schema, prompt, attempts=2):
    """Ask the model to fill in `schema`.

    Small models sometimes reply in plain text instead of calling the function.
    LangChain reports that as None, so retry, then fail with a clear message.
    """
    llm = chat(1024).with_structured_output(
        schema, method="function_calling", include_raw=True)
    for _ in range(attempts):
        parsed = llm.invoke(prompt).get("parsed")
        if parsed is not None:
            return parsed
    raise RuntimeError(
        f"The model did not return a {schema.__name__} after {attempts} attempts. "
        "Check that LAB_MODEL supports tool calling.")


def read_ticket(state: FlowState):
    t = ev.ticket(state["ticket_id"])
    return {"sender": t["sender"] if t else None, "message": t["message"] if t else ""}


def find_order_id(state: FlowState):
    spot = extract(OrderMention, "Extract the order number from this customer message.\n\n"
                                 f"Message: {state['message']}")
    m = ev.ORDER_ID.search((spot.order_id or "").upper())
    return {"order_id": m.group(1) if m else None}


def load_order(state: FlowState):
    oid = state.get("order_id")
    return {"order": ev.order(oid) if oid else None}


def route(state: FlowState):
    o = state.get("order")
    ok = state.get("sender") and o and o["customer"] == state["sender"]
    return "decide" if ok else "escalate"


def decide(state: FlowState):
    """Code, no LLM: the refund rule is plain Python."""
    days = state["order"]["days"]
    late = days > ev.REFUND_DAYS
    return {"verdict": Verdict(
        verdict="Deny" if late else "Approve",
        order_id=state["order_id"], days_since_delivery=days,
        rationale=f"Delivered {days} days ago; the refund window is {ev.REFUND_DAYS} days.")}


def escalate(state: FlowState):
    oid, o = state.get("order_id"), state.get("order")
    reasons = []
    if not state.get("sender"):
        reasons.append("the ticket could not be read")
    if not oid:
        reasons.append("no order number was found in the message")
    elif o is None:
        reasons.append(f"order {oid} was not found")
    elif o["customer"] != state.get("sender"):
        reasons.append(f"order {oid} belongs to a different customer")
    return {"verdict": Verdict(
        verdict="Needs human",
        rationale="Escalated to a human: " + "; ".join(reasons) + ".")}


_w = StateGraph(FlowState)
_w.add_node("read_ticket", read_ticket)      # code
_w.add_node("find_order_id", find_order_id)  # LLM extracts
_w.add_node("load_order", load_order)        # code
_w.add_node("decide", decide)                # code
_w.add_node("escalate", escalate)            # code
_w.add_edge(START, "read_ticket")
_w.add_edge("read_ticket", "find_order_id")
_w.add_edge("find_order_id", "load_order")
_w.add_conditional_edges("load_order", route, ["decide", "escalate"])
_w.add_edge("decide", END)
_w.add_edge("escalate", END)
WORKFLOW = _w.compile()


def run_workflow(case, config):
    return WORKFLOW.invoke({"ticket_id": ev.TICKET_ID}, config).get("verdict")


# ---------------------------------------------------------------- multi
SUPERVISOR = BASE + """

You are the supervisor. You route work; you never look up evidence yourself.
Specialists:
- tickets: who sent a support ticket and what it says
- orders: details of an order, and which orders belong to a customer email
A specialist cannot see this conversation. Put everything it needs (ticket id, order number, email address) in the task you send.
When the evidence is complete, apply the policy and answer."""


def specialist(name, description, tools, focus, iters):
    prompt = (f"You are the {name} specialist. {focus} Report only what the tools returned, "
              "with order ids, email addresses and days since delivery. "
              "Say plainly if something cannot be found.")
    agent = build_agent(name, tools, prompt, iters, max_tokens=2048, verdict=False)

    @tool(name, description=description)
    def delegate(task: str) -> str:
        return text_of(ask(agent, task)["messages"][-1])

    return delegate


def run_multi(case, config):
    tickets = specialist(
        "tickets", "Read a support ticket: who sent it and what it says.",
        [ev.get_ticket],
        "Always report the sender's email address and any order number in the message.", 5)
    orders = specialist(
        "orders", "Look up an order by id, or list the orders of a customer email.",
        [ev.get_order, ev.list_orders],
        "Always report which customer email each order belongs to.", 10)
    supervisor = build_agent(
        "supervisor", [tickets, orders], SUPERVISOR, iters=8, max_tokens=1024)
    return ask(supervisor, ev.task_text(case), config).get("structured_response")


DESIGNS = {
    "workflow": run_workflow,
    "single": run_single,
    "guided": run_guided,
    "guarded": run_guarded,
    "multi": run_multi,
}
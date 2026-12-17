"""Run every design on one case and print the comparison table.

  python run_lab.py --case known --designs workflow --runs 1
  python run_lab.py --case wrong_order --runs 3
  python run_lab.py --case missing --designs single multi
"""
import argparse
import os
import time

from langchain_core.callbacks import BaseCallbackHandler

import evidence as ev
from designs import DESIGNS


class Meter(BaseCallbackHandler):
    """Counts model calls, tool calls and tokens, including nested agents."""

    def __init__(self):
        self.model_calls = self.tool_calls = self.tokens = 0

    def on_llm_end(self, response, **kwargs):
        self.model_calls += 1
        for generations in response.generations:
            for gen in generations:
                usage = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
                self.tokens += usage.get("total_tokens", 0)

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.tool_calls += 1  # in the multi design this includes delegations


def setup_tracing():
    """Phoenix if PHOENIX_COLLECTOR_ENDPOINT is set.
    For LangSmith, set LANGSMITH_TRACING=true and LANGSMITH_API_KEY instead."""
    if os.getenv("PHOENIX_COLLECTOR_ENDPOINT"):
        from phoenix.otel import register
        register(project_name="refund-review-lab", auto_instrument=True)


def grade(v, case):
    want_verdict, want_order, want_days = case["expect"]
    if v is None:
        return False, False
    order_id = (v.order_id or "").strip().upper() or None
    cited = order_id == want_order and v.days_since_delivery == want_days
    return v.verdict == want_verdict, cited


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(ev.CASES), default="wrong_order")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--designs", nargs="+", choices=list(DESIGNS), default=list(DESIGNS))
    args = ap.parse_args()
    setup_tracing()

    rows = []
    for design in args.designs:
        ok_v = ok_c = calls = tools = tokens = 0
        seconds = 0.0
        for n in range(args.runs):
            case = ev.load_case(args.case)
            meter = Meter()
            config = {"callbacks": [meter], "recursion_limit": 200,
                      "run_name": f"{design}:{args.case}", "tags": [design, args.case]}
            start = time.perf_counter()
            try:
                verdict = DESIGNS[design](case, config)
                shown = "no answer"
            except Exception as exc:
                verdict = None
                status = getattr(exc, "status_code", None)
                detail = str(exc)
                key = os.getenv("LAB_API_KEY", "")
                if key:
                    detail = detail.replace(key, "[redacted]")
                status_text = f" HTTP {status}" if status is not None else ""
                shown = f"error: {type(exc).__name__}{status_text}: {detail}"
            seconds += time.perf_counter() - start
            v, c = grade(verdict, case)
            ok_v += v
            ok_c += c
            calls += meter.model_calls
            tools += meter.tool_calls
            tokens += meter.tokens
            if verdict is None:
                print(f"{design} run {n + 1}: {shown}")
            else:
                print(
                    f"{design} run {n + 1}: {verdict.verdict}"
                    f" | order={verdict.order_id}"
                    f" | days={verdict.days_since_delivery}"
                    f" | {verdict.rationale}"
                )
        r = args.runs
        rows.append((design, f"{ok_v}/{r}", f"{ok_c}/{r}", f"{calls / r:.1f}",
                     f"{tools / r:.1f}", f"{tokens / r:.0f}", f"{seconds / r:.1f}s"))

    want = ev.CASES[args.case]["expect"]
    print(f"\nCase: {args.case} | expected: {want[0]}"
          + (f", order {want[1]}, {want[2]} days" if want[1] else "") + "\n")
    print("| Design | Verdict correct | Citations correct | Model calls | Tool calls | Tokens | Latency |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
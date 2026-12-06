"""
Episode 02 - Step 4: Feeding Tool Errors Back to the Model & Enforcing Strict Timeouts

In production, external tools fail, raise business-rule exceptions, or hang indefinitely.
An unguarded tool exception crashes your entire backend; an unguarded slow API blocks workers.

This script demonstrates two critical resilience patterns:
  1. Scenario A (Tool Error Feedback): Catching domain exceptions (`ValueError`) inside the tool
     runner and returning structured JSON error feedback via `role="tool"` so the model self-corrects.
  2. Scenario B (Strict Per-Tool Timeout): Wrapping tool execution in a non-blocking `1.5s` timeout
     so a stalled carrier API never hangs the execution loop.
"""

import json
import os
import queue
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Tuple, Type
import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

TOOL_TIMEOUT_SECONDS = 1.5
MAX_COURTESY_CREDIT_USD = 25.0

# ==============================================================================
# Mock Backend State
# ==============================================================================
ORDERS_DB: Dict[str, Dict[str, Any]] = {
    "ORD-8821": {
        "order_id": "ORD-8821",
        "item": "Wireless Studio Headphones",
        "total_usd": 320.00,
        "tracking_number": "TRK-7741",
    },
    "ORD-5500": {
        "order_id": "ORD-5500",
        "item": "4K External Monitor",
        "total_usd": 599.00,
        "tracking_number": "TRK-HANG-99",
    },
}


# ==============================================================================
# Tool Schemas & Handlers (Including Real Failure Modes)
# ==============================================================================
class GetOrderDetailsArgs(BaseModel):
    order_id: str = Field(description="Order ID without '#', e.g. 'ORD-8821'.")


class TrackShipmentArgs(BaseModel):
    tracking_number: str = Field(description="Carrier tracking number.")


class IssueCourtesyCreditArgs(BaseModel):
    order_id: str = Field(description="Order ID receiving the courtesy credit.")
    amount_usd: float = Field(description="Credit amount in USD.")


def get_order_details(args: GetOrderDetailsArgs) -> Dict[str, Any]:
    normalized = args.order_id.lstrip("#").upper()
    if normalized not in ORDERS_DB:
        raise LookupError(f"Order '{normalized}' does not exist in ORDERS_DB.")
    return ORDERS_DB[normalized]


def track_shipment(args: TrackShipmentArgs) -> Dict[str, Any]:
    code = args.tracking_number.upper()
    if code == "TRK-HANG-99":
        # Simulate an unresponsive third-party carrier API stalling for 30 seconds!
        time.sleep(30.0)
    if code == "TRK-7741":
        return {"tracking_number": code, "status": "delayed", "delay_days": 4}
    raise LookupError(f"Tracking number '{code}' not found.")


def issue_courtesy_credit(args: IssueCourtesyCreditArgs) -> Dict[str, Any]:
    if args.amount_usd <= 0:
        raise ValueError("Credit amount must be positive.")
    if args.amount_usd > MAX_COURTESY_CREDIT_USD:
        raise ValueError(
            f"Policy violation: courtesy credit cannot exceed ${MAX_COURTESY_CREDIT_USD:.2f} "
            f"(requested ${args.amount_usd:.2f}). Retry with ${MAX_COURTESY_CREDIT_USD:.2f} and "
            f"explicitly tell the customer why their ${args.amount_usd:.2f} request was capped."
        )
    return {
        "order_id": args.order_id.lstrip("#").upper(),
        "approved_credit_usd": args.amount_usd,
        "max_policy_cap_usd": MAX_COURTESY_CREDIT_USD,
        "status": "credited",
    }


ToolEntry = Tuple[Type[BaseModel], Callable[[Any], Dict[str, Any]], str]

TOOL_REGISTRY: Dict[str, ToolEntry] = {
    "get_order_details": (
        GetOrderDetailsArgs,
        get_order_details,
        "Fetch order metadata and shipment tracking number.",
    ),
    "track_shipment": (
        TrackShipmentArgs,
        track_shipment,
        "Query external carrier service for live package status.",
    ),
    "issue_courtesy_credit": (
        IssueCourtesyCreditArgs,
        issue_courtesy_credit,
        "Apply a courtesy store credit to an order.",
    ),
}

TOOLS = [
    openai.pydantic_function_tool(schema_cls, name=name, description=desc)
    for name, (schema_cls, _, desc) in TOOL_REGISTRY.items()
]


# ==============================================================================
# Fault-Tolerant Tool Executor (Timeout + Error Serialization)
# ==============================================================================
def execute_tool_safely(
    name: str,
    raw_arguments: str,
    timeout_seconds: float = TOOL_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Run a registered tool inside an isolated daemon worker thread with a strict timeout.
    Never raises tool exceptions into the main loop; always returns a JSON-serializable dict.
    """
    if name not in TOOL_REGISTRY:
        return {"ok": False, "error_type": "UnknownToolError", "error": f"Tool '{name}' is not registered."}

    schema_cls, handler_fn, _ = TOOL_REGISTRY[name]
    start = time.perf_counter()

    try:
        validated_args = schema_cls.model_validate_json(raw_arguments)
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "latency_ms": round(elapsed_ms, 1),
            "error": str(exc),
        }

    outcome_queue: "queue.Queue[Tuple[bool, Any]]" = queue.Queue(maxsize=1)

    def _worker() -> None:
        try:
            outcome_queue.put((True, handler_fn(validated_args)))
        except Exception as exc:  # noqa: BLE001
            outcome_queue.put((False, exc))

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    try:
        succeeded, payload = outcome_queue.get(timeout=timeout_seconds)
        elapsed_ms = (time.perf_counter() - start) * 1000
        if succeeded:
            return {"ok": True, "latency_ms": round(elapsed_ms, 1), "data": payload}
        return {
            "ok": False,
            "error_type": type(payload).__name__,
            "latency_ms": round(elapsed_ms, 1),
            "error": str(payload),
        }
    except queue.Empty:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "ok": False,
            "error_type": "ToolTimeoutError",
            "latency_ms": round(elapsed_ms, 1),
            "error": (
                f"Tool '{name}' timed out after {timeout_seconds:.1f}s. "
                "The upstream service is currently unresponsive; do not retry the same call."
            ),
        }


def run_resilient_loop(client: OpenAI, user_prompt: str, max_iterations: int = 6) -> str:
    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a resilient e-commerce support assistant. Follow these rules strictly:\n"
                "1. Use the provided tools to fulfill the customer's request.\n"
                "2. If a tool fails due to a policy cap, retry with the maximum allowed amount.\n"
                "3. IMPORTANT: Whenever the approved credit is lower than the amount the customer "
                "originally asked for, explicitly mention both their requested amount and the "
                "$25.00 store policy cap in your final response.\n"
                "4. If an external service times out, apologize and share whatever order info is available."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    iteration = 0
    while iteration < max_iterations:
        iteration += 1
        console.print(f"[bold cyan]── Iteration {iteration}/{max_iterations}[/bold cyan]")
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOLS,
            temperature=0.0,
        )

        msg = response.choices[0].message
        messages.append(msg.model_dump())

        if not msg.tool_calls:
            return msg.content or ""

        for tc in msg.tool_calls:
            envelope = execute_tool_safely(tc.function.name, tc.function.arguments)
            status_color = "green" if envelope["ok"] else "red"
            console.print(
                f"  • [bold]{tc.function.name}[/bold]({tc.function.arguments}) -> "
                f"[{status_color}]{json.dumps(envelope)}[/{status_color}]"
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(envelope),
                }
            )

    return "We could not complete your request automatically; escalating to a human specialist."


def get_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "[bold red]ERROR:[/bold red] OPENAI_API_KEY not found. "
            "Please add your API key to the root `.env` file."
        )
        sys.exit(1)
    return OpenAI(timeout=15.0)


if __name__ == "__main__":
    openai_client = get_client()

    # --------------------------------------------------------------------------
    # Scenario A: Tool Exception Fed Back to Model -> Automatic Self-Correction
    # --------------------------------------------------------------------------
    console.rule("[bold yellow]Scenario A: Tool Error Feedback & Self-Correction")
    prompt_a = (
        "My order #ORD-8821 is delayed—please apply a $100.00 courtesy credit to my order right now."
    )
    console.print(Panel(prompt_a, title="Customer Prompt (Scenario A)", border_style="white"))
    reply_a = run_resilient_loop(openai_client, prompt_a)
    console.print(Panel(reply_a, title="Final Reply (Scenario A)", border_style="green"))

    # --------------------------------------------------------------------------
    # Scenario B: Hanging Carrier API -> Cut Off Cleanly at 1.5s Timeout
    # --------------------------------------------------------------------------
    console.print()
    console.rule("[bold red]Scenario B: Strict 1.5s Tool Timeout Against Hanging API")
    prompt_b = "Can you check the live carrier tracking status for my monitor order #ORD-5500?"
    console.print(Panel(prompt_b, title="Customer Prompt (Scenario B)", border_style="white"))
    reply_b = run_resilient_loop(openai_client, prompt_b)
    console.print(Panel(reply_b, title="Final Reply (Scenario B — Graceful Degradation)", border_style="yellow"))

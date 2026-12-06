"""
Episode 02 - Step 3: Multi-Step Backend Execution Loop (`while` + `max_iterations`)

Real-world tasks rarely finish in a single tool call. Often the output of Tool A reveals
an identifier needed for Tool B, whose output triggers an action in Tool C!

Scenario (3 Sequential Tool Hops + Final Synthesis):
  - Customer asks: "My order #ORD-8821 still hasn't arrived—can you check what happened
    and apply any delay compensation I qualify for?"
  - Iteration 1: Model calls `get_order_details("ORD-8821")` -> discovers `tracking_number="TRK-7741"`.
  - Iteration 2: Model calls `track_shipment("TRK-7741")` -> discovers `delay_days=4` (>= 3 days).
  - Iteration 3: Model calls `issue_courtesy_credit("ORD-8821", 25.0, ...)` -> applies $25 credit.
  - Iteration 4: Model stops calling tools (`finish_reason="stop"`) and replies to the customer.
"""

import json
import os
import sys
from typing import Any, Callable, Dict, List, Tuple, Type
import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

# ==============================================================================
# Mock Backend State
# ==============================================================================
ORDERS_DB: Dict[str, Dict[str, Any]] = {
    "ORD-8821": {
        "order_id": "ORD-8821",
        "item": "Wireless Studio Headphones",
        "total_usd": 320.00,
        "tracking_number": "TRK-7741",
    }
}

SHIPMENTS_DB: Dict[str, Dict[str, Any]] = {
    "TRK-7741": {
        "tracking_number": "TRK-7741",
        "carrier": "FastShip Express",
        "status": "delayed",
        "delay_days": 4,
        "last_hub": "Chicago Distribution Center",
        "revised_eta": "2026-12-06",
    }
}

ISSUED_CREDITS: List[Dict[str, Any]] = []


# ==============================================================================
# Tool Schemas & Handlers
# ==============================================================================
class GetOrderDetailsArgs(BaseModel):
    order_id: str = Field(description="Order ID without '#', e.g. 'ORD-8821'.")


class TrackShipmentArgs(BaseModel):
    tracking_number: str = Field(description="Carrier tracking number such as 'TRK-7741'.")


class IssueCourtesyCreditArgs(BaseModel):
    order_id: str = Field(description="Order ID receiving the credit.")
    amount_usd: float = Field(description="Courtesy credit amount in USD.")
    reason: str = Field(description="Short audit reason for issuing the credit.")


def get_order_details(args: GetOrderDetailsArgs) -> Dict[str, Any]:
    order = ORDERS_DB.get(args.order_id.lstrip("#").upper())
    if not order:
        return {"error": f"Order {args.order_id} not found."}
    return order


def track_shipment(args: TrackShipmentArgs) -> Dict[str, Any]:
    shipment = SHIPMENTS_DB.get(args.tracking_number.upper())
    if not shipment:
        return {"error": f"Tracking number {args.tracking_number} not found."}
    return shipment


def issue_courtesy_credit(args: IssueCourtesyCreditArgs) -> Dict[str, Any]:
    record = {
        "credit_id": f"CRD-{100 + len(ISSUED_CREDITS) + 1}",
        "order_id": args.order_id.lstrip("#").upper(),
        "amount_usd": args.amount_usd,
        "reason": args.reason,
        "status": "applied",
    }
    ISSUED_CREDITS.append(record)
    return record


ToolEntry = Tuple[Type[BaseModel], Callable[[Any], Dict[str, Any]], str]

TOOL_REGISTRY: Dict[str, ToolEntry] = {
    "get_order_details": (
        GetOrderDetailsArgs,
        get_order_details,
        "Look up order metadata including its shipment tracking_number.",
    ),
    "track_shipment": (
        TrackShipmentArgs,
        track_shipment,
        "Query live carrier tracking status and delay_days using a tracking_number.",
    ),
    "issue_courtesy_credit": (
        IssueCourtesyCreditArgs,
        issue_courtesy_credit,
        "Apply a courtesy store credit to the customer's order.",
    ),
}

TOOLS = [
    openai.pydantic_function_tool(schema_cls, name=name, description=desc)
    for name, (schema_cls, _, desc) in TOOL_REGISTRY.items()
]


def get_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "[bold red]ERROR:[/bold red] OPENAI_API_KEY not found. "
            "Please add your API key to the root `.env` file."
        )
        sys.exit(1)
    return OpenAI()


# ==============================================================================
# Core Backend Execution Loop
# ==============================================================================
def run_execution_loop(
    client: OpenAI,
    user_message: str,
    max_iterations: int = 6,
) -> str:
    """
    Stateful backend loop that alternates between LLM reasoning and local tool execution
    until `finish_reason == 'stop'` or `max_iterations` is reached.
    """
    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an e-commerce support agent. Follow company policy strictly:\n"
                "1. Look up the order first to find its tracking number.\n"
                "2. Check the live carrier shipment status.\n"
                "3. If a shipment is delayed by 3 or more days, automatically issue a $25.00 "
                "courtesy credit before replying to the customer."
            ),
        },
        {"role": "user", "content": user_message},
    ]

    iteration = 0
    while iteration < max_iterations:
        iteration += 1
        console.rule(f"[bold cyan]Loop Iteration {iteration} / {max_iterations}")

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOLS,
            temperature=0.0,
        )

        choice = response.choices[0]
        assistant_msg = choice.message
        messages.append(assistant_msg.model_dump())

        # Exit condition: the model decided no further tool calls are needed
        if not assistant_msg.tool_calls:
            console.print(
                f"[bold green]✓ Model returned finish_reason='{choice.finish_reason}'. Exiting loop.[/bold green]"
            )
            return assistant_msg.content or ""

        # Otherwise execute every requested tool call and append `role="tool"` outputs
        for tc in assistant_msg.tool_calls:
            schema_cls, handler_fn, _ = TOOL_REGISTRY[tc.function.name]
            validated_args = schema_cls.model_validate_json(tc.function.arguments)
            output = handler_fn(validated_args)

            console.print(
                f"  [bold magenta]Tool Call:[/bold magenta] {tc.function.name}({tc.function.arguments})\n"
                f"  [bold blue]Tool Output:[/bold blue] {json.dumps(output)}"
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(output),
                }
            )

    raise RuntimeError(f"Execution loop exceeded max_iterations={max_iterations} without stopping!")


if __name__ == "__main__":
    openai_client = get_client()

    customer_prompt = (
        "My order #ORD-8821 still hasn't arrived! Can you check what happened to my package "
        "and apply any delay compensation I qualify for?"
    )
    console.print(Panel(customer_prompt, title="Customer Request", border_style="white"))

    final_reply = run_execution_loop(openai_client, customer_prompt, max_iterations=6)

    console.print()
    console.print(Panel(final_reply, title="Final Customer Response", border_style="green"))


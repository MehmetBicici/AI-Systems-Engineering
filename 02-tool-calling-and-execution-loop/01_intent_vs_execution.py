"""
Episode 02 - Step 1: Intent Generation vs. Backend Code Execution

A common misconception is that "Function Calling" means the LLM executes your Python functions.
In reality, the LLM NEVER sees your function body and NEVER connects to your database.

This script proves the separation of responsibilities step by step:
  1. Turn 1 (LLM): Emits a plain JSON intent (`name` + `arguments`) — `DB_EXECUTION_COUNT` stays 0!
  2. Backend (Your Python Code): Parses the arguments and runs the deterministic function (`DB_EXECUTION_COUNT` -> 1).
  3. Turn 2 (LLM): Reads the `role="tool"` output and writes the final user-facing answer.
"""

import json
import os
import sys
from typing import Any, Dict, List
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionToolParam
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

# Global counter to prove WHEN our backend database function actually runs
DB_EXECUTION_COUNT = 0

MOCK_ORDERS_DB: Dict[str, Dict[str, Any]] = {
    "ORD-8821": {
        "order_id": "ORD-8821",
        "item": "Wireless Studio Headphones",
        "total_usd": 320.00,
        "status": "in_transit",
        "estimated_delivery": "2026-12-06",
    }
}


def get_order_details(order_id: str) -> Dict[str, Any]:
    """Deterministic Python function running on OUR backend server."""
    global DB_EXECUTION_COUNT
    DB_EXECUTION_COUNT += 1
    normalized_id = order_id.lstrip("#").upper()
    return MOCK_ORDERS_DB.get(normalized_id, {"error": f"Order {normalized_id} not found"})


# Notice we ONLY send the function's name, description, and JSON Schema—NEVER its Python code!
TOOLS: List[ChatCompletionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "get_order_details",
            "description": "Fetch order item, total price, and delivery status from the orders database.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order identifier such as ORD-8821.",
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    }
]


def get_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "[bold red]ERROR:[/bold red] OPENAI_API_KEY not found. "
            "Please add your API key to the root `.env` file."
        )
        sys.exit(1)
    return OpenAI()


def main() -> None:
    client = get_client()
    user_question = "Where is my order #ORD-8821 and how much did I pay for it?"

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": "You are a helpful e-commerce order support assistant."},
        {"role": "user", "content": user_question},
    ]

    # ==========================================================================
    # STEP 1: First LLM Call — Model Emits a Tool Call Intent (No Code Executed!)
    # ==========================================================================
    console.rule("[bold cyan]Step 1: First API Call (Model Generates Intent Only)")
    first_response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=TOOLS,
        temperature=0.0,
    )

    choice = first_response.choices[0]
    assistant_msg = choice.message
    tool_call = (assistant_msg.tool_calls or [])[0]

    console.print(
        Panel(
            f"[bold]finish_reason:[/bold] {choice.finish_reason}\n"
            f"[bold]message.content:[/bold] {assistant_msg.content}\n"
            f"[bold]tool_call.id:[/bold] {tool_call.id}\n"
            f"[bold]tool_call.function.name:[/bold] {tool_call.function.name!r}  (plain string!)\n"
            f"[bold]tool_call.function.arguments:[/bold] {tool_call.function.arguments!r}  (plain JSON string!)\n\n"
            f"[bold yellow]DB_EXECUTION_COUNT right now = {DB_EXECUTION_COUNT}[/bold yellow] "
            "(Proof: OpenAI did NOT run our Python function!)",
            title="Raw Model Response After Turn 1",
            border_style="cyan",
        )
    )

    # ==========================================================================
    # STEP 2: Deterministic Execution Inside OUR Backend
    # ==========================================================================
    console.rule("[bold magenta]Step 2: Backend Executes Python Function Locally")

    if tool_call.function.name == "get_order_details":
        parsed_args = json.loads(tool_call.function.arguments)
        tool_output = get_order_details(order_id=parsed_args["order_id"])
    else:
        raise ValueError(f"Unknown tool requested: {tool_call.function.name}")

    console.print(
        Panel(
            f"[bold green]DB_EXECUTION_COUNT after local call = {DB_EXECUTION_COUNT}[/bold green]\n"
            f"[bold]Returned Data:[/bold] {json.dumps(tool_output, indent=2)}",
            title="Deterministic Backend Execution Result",
            border_style="magenta",
        )
    )

    # ==========================================================================
    # STEP 3: Second LLM Call — Feed Tool Result Back (`role="tool"`)
    # ==========================================================================
    console.rule("[bold green]Step 3: Second API Call (Feed Tool Output Back to Model)")

    # Both the assistant's tool_calls message and our matching tool result must be appended
    messages.append(assistant_msg.model_dump())
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(tool_output),
        }
    )

    second_response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=TOOLS,
        temperature=0.0,
    )

    final_choice = second_response.choices[0]
    console.print(
        Panel(
            f"[bold]finish_reason:[/bold] {final_choice.finish_reason}\n\n"
            f"{final_choice.message.content}",
            title="Final Customer Response",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()


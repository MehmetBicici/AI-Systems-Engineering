"""
Episode 01 - Step 1: Why Raw Text and Legacy JSON Mode Fail in Production

This script demonstrates why two pre-Structured-Outputs approaches are too fragile
for automated backend pipelines:
  1. Level 1: Prompt-only JSON requests (prone to Markdown fences & prose wrappers)
  2. Level 2: Legacy JSON Mode (`type: "json_object"`) (valid JSON syntax, zero schema guarantee)
"""

import json
import os
import sys
from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()


def get_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "[bold red]ERROR:[/bold red] OPENAI_API_KEY not found. "
            "Please add your API key to the root `.env` file."
        )
        sys.exit(1)
    return OpenAI()


CUSTOMER_MESSAGE = (
    "My credit card was charged twice for order #ORD-8821! "
    "There is an extra $1,200.00 charge—please refund it immediately!"
)


def demo_level_1_prompt_only(client: OpenAI) -> None:
    """Level 1: Asking for JSON via prompt instructions alone."""
    console.rule("[bold yellow]Level 1: Prompt-Only JSON Request")

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": (
                    f"Analyze this customer message and return the urgency and amount as JSON:\n"
                    f"{CUSTOMER_MESSAGE}"
                ),
            }
        ],
        temperature=0.3,
    )

    raw_output = response.choices[0].message.content or ""
    console.print(Panel(raw_output, title="Raw Model Output", border_style="yellow"))

    # Downstream backend attempting to parse the response directly:
    try:
        parsed = json.loads(raw_output)
        priority = parsed["priority"]
        console.print(f"[green]Parsed priority:[/green] {priority}")
    except json.JSONDecodeError as err:
        console.print(
            f"[bold red]json.loads() CRASHED (JSONDecodeError):[/bold red] {err}\n"
            "-> Any conversational text or ```json fence immediately breaks the parser."
        )
    except KeyError as err:
        console.print(
            f"[bold red]Downstream Code CRASHED (KeyError):[/bold red] Missing expected key {err}\n"
            f"-> Actual keys returned by the model: {list(parsed.keys())}"
        )


def demo_level_2_json_mode(client: OpenAI) -> None:
    """Level 2: Legacy JSON Mode (`type: 'json_object'`) — valid syntax, no schema enforcement."""
    console.rule("[bold cyan]Level 2: Legacy JSON Mode (type='json_object')")

    # Note: OpenAI requires the word 'JSON' to appear in the prompt when using json_object mode,
    # otherwise the API raises a 400 BadRequestError.
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "Analyze the customer support message and output the result in JSON.",
            },
            {"role": "user", "content": CUSTOMER_MESSAGE},
        ],
        temperature=0.2,
    )

    raw_json = response.choices[0].message.content or "{}"
    console.print(Panel(raw_json, title="JSON Mode Output (Syntactically Valid JSON)", border_style="cyan"))

    data = json.loads(raw_json)  # Guaranteed to parse as JSON, so json.loads() succeeds.

    # HOWEVER, THERE IS ZERO SCHEMA ENFORCEMENT:
    # Our downstream service strictly expects `priority` ('low'|'medium'|'high') and `amount` (float).
    expected_keys = {"priority", "amount"}
    actual_keys = set(data.keys())

    console.print(f"Expected Schema Keys : [bold]{expected_keys}[/bold]")
    console.print(f"Actual Returned Keys : [bold magenta]{actual_keys}[/bold magenta]")

    if not expected_keys.issubset(actual_keys):
        console.print(
            "\n[bold red]SCHEMA DRIFT DETECTED![/bold red] Even though the JSON syntax is valid, "
            "field names and value types are unconstrained, breaking downstream automation."
        )


if __name__ == "__main__":
    openai_client = get_client()
    demo_level_1_prompt_only(openai_client)
    console.print()
    demo_level_2_json_mode(openai_client)

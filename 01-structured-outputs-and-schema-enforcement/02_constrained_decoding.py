"""
Episode 01 - Step 2: Gate 1 — Constrained Decoding & Pydantic Schema Design

This script shows how OpenAI Structured Outputs (`client.chat.completions.parse`)
locks probabilistic token generation into a strict Pydantic contract.

Key engineering takeaways:
  1. Single Source of Truth: Your Pydantic class is automatically compiled into a strict JSON Schema.
  2. Field Ordering Pro-Tip: Placing `reasoning` FIRST forces the autoregressive model to think
     before committing to classification fields.
  3. `Literal` enums guarantee exact discrete values for safe `if/else` downstream automation.
"""

import json
import os
import sys
from typing import Literal
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

load_dotenv()
console = Console()


# ==============================================================================
# 1. Define the Data Contract with Pydantic
# ==============================================================================
class SupportTicketAnalysis(BaseModel):
    # PRO-TIP: Models generate tokens top-to-bottom. Placing `reasoning` first
    # forces Chain-of-Thought analysis before deciding `category` and `priority`.
    reasoning: str = Field(
        description="Brief technical and financial analysis of the issue before making decisions."
    )
    category: Literal["billing", "defective_product", "shipping", "account"] = Field(
        description="Primary support ticket category."
    )
    priority: Literal["low", "medium", "high"] = Field(
        description="Urgency level of the support request."
    )
    disputed_amount_usd: float = Field(
        description="Disputed monetary amount in USD mentioned by the customer, or 0.0 if none."
    )
    requires_immediate_action: bool = Field(
        description="Whether an on-call specialist must intervene immediately."
    )


def get_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "[bold red]ERROR:[/bold red] OPENAI_API_KEY not found. "
            "Please add your API key to the root `.env` file."
        )
        sys.exit(1)
    return OpenAI()


def trigger_downstream_automation(ticket: SupportTicketAnalysis) -> None:
    """Execute deterministic backend logic safely using the strongly typed object."""
    console.rule("[bold green]Downstream Backend Automation")

    if ticket.priority == "high" and ticket.requires_immediate_action:
        console.print(
            f"[bold red][ALERT][/bold red] Paging on-call billing team on Slack! "
            f"(Category: {ticket.category} | Disputed: ${ticket.disputed_amount_usd:,.2f})"
        )
    elif ticket.priority == "medium":
        console.print("[yellow][QUEUE][/yellow] Routed to standard support queue (SLA: 4 hours).")
    else:
        console.print("[green][AUTO-REPLY][/green] Sent automated help-center article via email.")


def main() -> None:
    client = get_client()

    # 1. Inspect the JSON Schema automatically generated from our Pydantic model:
    console.rule("[bold blue]JSON Schema Generated from Pydantic")
    schema_str = json.dumps(SupportTicketAnalysis.model_json_schema(), indent=2)
    console.print(Syntax(schema_str, "json", theme="monokai", word_wrap=True))

    # 2. Call OpenAI with Constrained Decoding (`response_format=SupportTicketAnalysis`)
    # Note: No example JSON is needed inside the prompt!
    customer_message = (
        "Hi, I ordered wireless headphones last night for $1,200.00 (#ORD-8821), "
        "but my credit card statement shows two separate $1,200.00 charges! "
        "Please reverse the duplicate charge right away."
    )

    console.rule("[bold magenta]Gate 1: OpenAI Constrained Decoding Call")
    completion = client.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "You are a backend triage engine that analyzes incoming support tickets.",
            },
            {"role": "user", "content": customer_message},
        ],
        response_format=SupportTicketAnalysis,
        temperature=0.0,
    )

    message = completion.choices[0].message

    # Always check for safety refusals before accessing `.parsed`
    if message.refusal:
        console.print(f"[bold red]Model refused request:[/bold red] {message.refusal}")
        return

    # Strongly typed, validated Python instance
    ticket: SupportTicketAnalysis = message.parsed  # type: ignore[assignment]

    console.print(
        Panel(
            f"[bold]Type:[/bold] {type(ticket).__name__}\n"
            f"[bold]Reasoning (Generated First):[/bold] {ticket.reasoning}\n"
            f"[bold]Category:[/bold] {ticket.category}\n"
            f"[bold]Priority:[/bold] {ticket.priority}\n"
            f"[bold]Disputed Amount:[/bold] ${ticket.disputed_amount_usd:,.2f}\n"
            f"[bold]Immediate Action:[/bold] {ticket.requires_immediate_action}",
            title="Parsed Pydantic Instance (SupportTicketAnalysis)",
            border_style="green",
        )
    )

    # 3. Safely trigger deterministic downstream business workflows
    trigger_downstream_automation(ticket)


if __name__ == "__main__":
    main()

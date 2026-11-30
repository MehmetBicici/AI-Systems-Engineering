"""
Episode 01 - Step 3: Gate 2 — Pydantic Business Rules & Self-Correction Retry Loop

Constrained Decoding (Gate 1) guarantees SYNTAX and DATA TYPES (`float`, `str`, `bool`),
but it does NOT know your company's internal BUSINESS RULES (domain invariants).

Scenario:
  - A customer requests a full $1,200.00 refund for broken headphones.
  - Company Policy (Domain Invariant): Automated agents may approve at most $500.00.
    Claims above $500.00 must cap `approved_refund_usd` at $500.00, set
    `escalate_to_human=True`, and assign `priority='high'`. Furthermore, a refund
    can never exceed `order_total_usd`.
  - On Attempt 1, the model outputs a structurally valid JSON with `approved_refund_usd: 1200.0`.
  - Gate 2 (Pydantic `@model_validator`) catches the policy violation and raises `ValidationError`.
  - Our retry loop feeds the exact validation error back to the model, enabling Self-Correction!
"""

import os
import sys
from typing import Any, Dict, List, Literal
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError, model_validator
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

MAX_AUTO_REFUND_USD = 500.0


# ==============================================================================
# Gate 1 Schema: Generation Contract (Enforced via Constrained Decoding)
# ==============================================================================
class RefundDraft(BaseModel):
    reasoning: str = Field(
        description="Step-by-step justification for the refund decision."
    )
    order_total_usd: float = Field(
        description="Total order amount in USD."
    )
    priority: Literal["low", "medium", "high"] = Field(
        description="Ticket priority level."
    )
    approved_refund_usd: float = Field(
        description="Automatically approved refund amount in USD."
    )
    escalate_to_human: bool = Field(
        description="Whether this ticket must be escalated to a human specialist."
    )
    customer_reply: str = Field(
        description="Short, polite response message to send to the customer."
    )


# ==============================================================================
# Gate 2 Schema: Application-Side Business Rule Enforcement
# ==============================================================================
class EnforcedRefundDecision(RefundDraft):
    @model_validator(mode="after")
    def enforce_company_refund_policy(self) -> "EnforcedRefundDecision":
        # Invariant 1: Refunds cannot be negative
        if self.approved_refund_usd < 0:
            raise ValueError("approved_refund_usd cannot be negative.")

        # Invariant 2: Refunds can never exceed the original order total
        if self.approved_refund_usd > self.order_total_usd:
            raise ValueError(
                f"approved_refund_usd (${self.approved_refund_usd:.2f}) cannot exceed "
                f"order_total_usd (${self.order_total_usd:.2f})."
            )

        # Invariant 3: Automated approval cap ($500.00 max)
        if self.approved_refund_usd > MAX_AUTO_REFUND_USD:
            raise ValueError(
                f"Company policy violation: Maximum automated refund is ${MAX_AUTO_REFUND_USD:.2f} "
                f"(got ${self.approved_refund_usd:.2f}). Cap `approved_refund_usd` at "
                f"${MAX_AUTO_REFUND_USD:.2f}, set `escalate_to_human=True`, and set `priority='high'` "
                f"so a specialist can review the remaining balance."
            )

        return self


def get_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "[bold red]ERROR:[/bold red] OPENAI_API_KEY not found. "
            "Please add your API key to the root `.env` file."
        )
        sys.exit(1)
    return OpenAI()


def generate_enforced_decision(
    client: OpenAI,
    ticket_text: str,
    max_retries: int = 3,
) -> EnforcedRefundDecision:
    """Run Constrained Decoding + Pydantic Domain Validation + Error-Feedback Retry Loop."""
    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an e-commerce refund decision engine. "
                "Review the order metadata and customer message to produce a refund decision."
            ),
        },
        {"role": "user", "content": ticket_text},
    ]

    for attempt in range(1, max_retries + 1):
        console.rule(f"[bold cyan]Attempt {attempt} of {max_retries}")

        # GATE 1: Structurally guaranteed draft via Constrained Decoding
        completion = client.chat.completions.parse(
            model="gpt-4o-mini",
            messages=messages,
            response_format=RefundDraft,
            temperature=0.0,
        )

        message = completion.choices[0].message
        raw_json = message.content or "{}"
        draft: RefundDraft = message.parsed  # type: ignore[assignment]

        console.print(
            Panel(
                raw_json,
                title=f"Gate 1 Output — Structurally Valid JSON (Attempt {attempt})",
                border_style="blue",
            )
        )

        # GATE 2: Validate Domain & Business Invariants with Pydantic
        try:
            validated = EnforcedRefundDecision.model_validate(draft.model_dump())
            console.print(
                f"[bold green]✓ Gate 2 (Pydantic Business Rules) PASSED on Attempt {attempt}![/bold green]"
            )
            return validated

        except ValidationError as err:
            error_details = "; ".join(e["msg"] for e in err.errors())
            console.print(
                Panel(
                    error_details,
                    title=f"[bold red]✗ Gate 2 Rejected Output (ValidationError - Attempt {attempt})[/bold red]",
                    border_style="red",
                )
            )

            if attempt == max_retries:
                raise RuntimeError(
                    f"Failed to satisfy schema invariants after {max_retries} attempts: {error_details}"
                ) from err

            # SELF-CORRECTION FEEDBACK:
            # Append the model's faulty JSON output and the exact Pydantic error message!
            messages.append({"role": "assistant", "content": raw_json})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON output failed business-rule validation:\n"
                        f"{error_details}\n"
                        f"Please correct the values to comply with all rules and regenerate."
                    ),
                }
            )
            console.print("[yellow]↺ Feeding validation error back to the model for retry...[/yellow]\n")

    raise RuntimeError("Unexpected end of retry loop.")


if __name__ == "__main__":
    openai_client = get_client()

    sample_ticket = (
        "Order ID: #ORD-9042 | Order Total: $1200.00\n"
        "Customer Message: 'The $1,200 studio headphones I ordered arrived completely shattered "
        "out of the box! They are unusable—I demand a full $1,200 refund immediately!'"
    )

    console.print(Panel(sample_ticket, title="Incoming Support Ticket", border_style="white"))

    final_decision = generate_enforced_decision(openai_client, sample_ticket, max_retries=3)

    console.print()
    console.print(
        Panel(
            f"[bold]Reasoning:[/bold] {final_decision.reasoning}\n"
            f"[bold]Order Total:[/bold] ${final_decision.order_total_usd:,.2f}\n"
            f"[bold]Approved Auto-Refund:[/bold] ${final_decision.approved_refund_usd:,.2f}\n"
            f"[bold]Priority:[/bold] {final_decision.priority}\n"
            f"[bold]Escalate to Human:[/bold] {final_decision.escalate_to_human}\n"
            f"[bold]Customer Reply:[/bold] {final_decision.customer_reply}",
            title="Final Enforced Decision (EnforcedRefundDecision)",
            border_style="green",
        )
    )

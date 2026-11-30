"""
Episode 01 - Step 4: End-to-End Production Pipeline (Timeout + Retry + Escalation + Safe Fallback)

A production AI component must degrade gracefully under every failure mode:
  1. Constrained Decoding (`gpt-4o-mini`) with an explicit request timeout
  2. Pydantic Domain Validation + Error-Feedback Retry (`max_retries`)
  3. Fallback Tier 1 (Model Escalation): Escalate to a stronger model (`gpt-4o`) if retries fail
  4. Fallback Tier 2 (Graceful Degradation): If all models or the API fail, never crash with an
     unhandled 500 error—return a deterministic safe object flagged with `needs_human_review=True`.
"""

import os
import sys
from typing import Any, Callable, Dict, List, Literal, Optional
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field, ValidationError, model_validator
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()


# ==============================================================================
# Schema Layers
# ==============================================================================
class TicketLLMOutput(BaseModel):
    reasoning: str = Field(description="Concise technical analysis behind the decision.")
    category: Literal["billing", "defective_product", "shipping", "other"]
    priority: Literal["low", "medium", "high"]
    approved_refund_usd: float = Field(description="Approved automated refund amount in USD.")
    customer_reply: str = Field(description="Response message to send to the customer.")


class ValidatedTicketOutput(TicketLLMOutput):
    @model_validator(mode="after")
    def enforce_production_invariants(self) -> "ValidatedTicketOutput":
        # Check 1 (Numeric Bound): Global automated payout cap ($0.00 - $500.00)
        if self.approved_refund_usd < 0 or self.approved_refund_usd > 500.0:
            raise ValueError(
                f"approved_refund_usd must be between $0.00 and $500.00 "
                f"(got ${self.approved_refund_usd:.2f})."
            )

        # Check 2 (Cross-Field Business Rule): Shipping delays max out at $50.00 courtesy credit,
        # and any payout >= $200.00 must be flagged as priority='high' for finance audit.
        if self.category == "shipping" and self.approved_refund_usd > 50.0:
            raise ValueError(
                f"For shipping issues (category='shipping'), automated courtesy refunds "
                f"cannot exceed $50.00 while the package is still in transit "
                f"(got ${self.approved_refund_usd:.2f})."
            )
        if self.approved_refund_usd >= 200.0 and self.priority != "high":
            raise ValueError(
                f"Payouts of $200.00 or more (got ${self.approved_refund_usd:.2f}) "
                f"must set priority='high' for financial audit."
            )

        # Check 3 (Outbound Guardrail): Ensure polite customer reply without internal jargon leaks
        reply_clean = self.customer_reply.strip()
        if len(reply_clean) < 20:
            raise ValueError(
                "customer_reply is too short; provide a clear, polite message (at least 20 characters)."
            )
        forbidden_terms = ("pydantic", "schema", "validation error", "json")
        leaked = [term for term in forbidden_terms if term in reply_clean.lower()]
        if leaked:
            raise ValueError(
                f"customer_reply must not leak internal technical terms to the customer: {leaked}."
            )

        return self


class ProductionTriageResult(BaseModel):
    """Unified output contract guaranteed to be returned to callers under all conditions."""

    status: Literal["ai_resolved", "escalated_model_resolved", "fallback_human_queue"]
    model_used: str
    attempts_made: int
    needs_human_review: bool
    category: Literal["billing", "defective_product", "shipping", "other"]
    priority: Literal["low", "medium", "high"]
    approved_refund_usd: float
    customer_reply: str
    fallback_reason: Optional[str] = None


def get_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "[bold red]ERROR:[/bold red] OPENAI_API_KEY not found. "
            "Please add your API key to the root `.env` file."
        )
        sys.exit(1)
    # Production best practice: always enforce an explicit network timeout
    return OpenAI(timeout=15.0)


def _try_model_with_retries(
    client: OpenAI,
    model_name: str,
    ticket_text: str,
    max_retries: int,
    extra_validator: Optional[Callable[[ValidatedTicketOutput], None]] = None,
) -> tuple[ValidatedTicketOutput, int]:
    """Execute a model with Constrained Decoding and a Pydantic validation retry loop."""
    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": "Analyze the support ticket and produce a compliant refund decision.",
        },
        {"role": "user", "content": ticket_text},
    ]

    for attempt in range(1, max_retries + 1):
        console.print(f"  [dim]-> Calling `{model_name}` (Attempt {attempt}/{max_retries})...[/dim]")
        completion = client.chat.completions.parse(
            model=model_name,
            messages=messages,
            response_format=TicketLLMOutput,
            temperature=0.0,
        )

        msg = completion.choices[0].message
        if msg.refusal:
            raise ValueError(f"Model safety refusal: {msg.refusal}")

        raw_json = msg.content or "{}"
        draft: TicketLLMOutput = msg.parsed  # type: ignore[assignment]

        try:
            validated = ValidatedTicketOutput.model_validate(draft.model_dump())
            if extra_validator is not None:
                extra_validator(validated)
            return validated, attempt
        except (ValidationError, ValueError) as err:
            console.print(f"  [yellow]✗ Validation failed ({model_name}):[/yellow] {err}")
            if attempt == max_retries:
                raise
            messages.append({"role": "assistant", "content": raw_json})
            messages.append(
                {
                    "role": "user",
                    "content": f"Validation error: {err}. Fix the values and regenerate.",
                }
            )

    raise RuntimeError("Retry budget exhausted.")


def process_support_ticket(
    client: OpenAI,
    ticket_text: str,
    primary_model: str = "gpt-4o-mini",
    fallback_model: str = "gpt-4o",
    max_retries: int = 2,
    extra_validator: Optional[Callable[[ValidatedTicketOutput], None]] = None,
) -> ProductionTriageResult:
    """
    Fault-tolerant service function.
    Never leaks unhandled LLM/validation exceptions to callers; always returns a
    valid `ProductionTriageResult`.
    """
    total_attempts = 0

    # STAGE 1: Fast, cost-efficient primary model (`gpt-4o-mini`) + retries
    try:
        validated, used = _try_model_with_retries(
            client, primary_model, ticket_text, max_retries, extra_validator
        )
        return ProductionTriageResult(
            status="ai_resolved",
            model_used=primary_model,
            attempts_made=used,
            needs_human_review=validated.priority == "high",
            category=validated.category,
            priority=validated.priority,
            approved_refund_usd=validated.approved_refund_usd,
            customer_reply=validated.customer_reply,
        )
    except (ValidationError, ValueError, OpenAIError) as primary_err:
        total_attempts += max_retries
        last_error = str(primary_err)
        console.print(
            f"[bold yellow]! Primary model (`{primary_model}`) exhausted retries. "
            f"Escalating to `{fallback_model}`...[/bold yellow]"
        )

    # STAGE 2: Fallback Tier 1 — Model Escalation (`gpt-4o`)
    try:
        validated, used = _try_model_with_retries(
            client, fallback_model, ticket_text, max_retries=1, extra_validator=extra_validator
        )
        total_attempts += used
        return ProductionTriageResult(
            status="escalated_model_resolved",
            model_used=fallback_model,
            attempts_made=total_attempts,
            needs_human_review=True,
            category=validated.category,
            priority=validated.priority,
            approved_refund_usd=validated.approved_refund_usd,
            customer_reply=validated.customer_reply,
        )
    except (ValidationError, ValueError, OpenAIError) as escalation_err:
        total_attempts += 1
        last_error = str(escalation_err)
        console.print(
            "[bold red]! Escalated model also failed validation or encountered an API error. "
            "Activating deterministic Safe Fallback![/bold red]"
        )

    # STAGE 3: Fallback Tier 2 — Deterministic Safe Default (Graceful Degradation)
    # Hold automated payout at $0.00 and route safely to a human review queue.
    return ProductionTriageResult(
        status="fallback_human_queue",
        model_used="deterministic_fallback",
        attempts_made=total_attempts,
        needs_human_review=True,
        category="other",
        priority="high",
        approved_refund_usd=0.0,
        customer_reply=(
            "We have received your request and routed it directly to a senior support "
            "specialist for priority review. We will follow up shortly."
        ),
        fallback_reason=last_error,
    )


if __name__ == "__main__":
    openai_client = get_client()

    # --------------------------------------------------------------------------
    # Scenario A: Live Production Flow (Resolved automatically or via self-correction)
    # --------------------------------------------------------------------------
    console.rule("[bold green]Scenario A: Standard Production Traffic")
    ticket_a = (
        "Order #ORD-301 | Total: $850.00. My package has been stuck at the local depot "
        "for two days—please refund the entire $850.00 immediately!"
    )
    result_a = process_support_ticket(openai_client, ticket_a)
    console.print(
        Panel(
            result_a.model_dump_json(indent=2),
            title="Scenario A Result (ProductionTriageResult)",
            border_style="green",
        )
    )

    # --------------------------------------------------------------------------
    # Scenario B: Exhausted Retries -> Safe Fallback Prevents System Crash
    # --------------------------------------------------------------------------
    console.print()
    console.rule("[bold magenta]Scenario B: Safe Fallback Simulation (Zero Downtime)")

    def simulated_ledger_conflict(_: ValidatedTicketOutput) -> None:
        raise ValueError("Simulated upstream accounting ledger conflict!")

    result_b = process_support_ticket(
        openai_client,
        ticket_a,
        max_retries=2,
        extra_validator=simulated_ledger_conflict,
    )
    console.print(
        Panel(
            result_b.model_dump_json(indent=2),
            title="Scenario B Result — Gracefully Routed to Human Queue",
            border_style="yellow",
        )
    )

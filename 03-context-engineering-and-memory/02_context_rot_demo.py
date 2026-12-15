"""
Episode 03 - Step 2: Context Rot & "Lost in the Middle" Live Experiment

More tokens != smarter answers.
When engineers dump unfiltered logs, stale FAQ blocks, and redundant tool outputs into a
context window, three production failures occur simultaneously:
  1. Attention degrades ("Context Rot" / "Lost in the Middle")—critical rules get diluted by noise.
  2. Token costs multiply dramatically on every single turn.
  3. Latency increases because the model must prefill thousands of irrelevant tokens.

This script runs the EXACT same question twice against `gpt-4o-mini`:
  - Run A (Clean Context): Focused signal only (~150 tokens).
  - Run B (Bloated Context): Same critical fact buried in the middle of ~8,000+ tokens of
    stale support logs and conflicting generic policies.
"""

import os
import sys
import time
from typing import Dict, Any
from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()
console = Console()

MODEL_NAME = "gpt-4o-mini"

# The ONE critical fact (the "needle") that actually answers the user's question:
CRITICAL_VIP_OVERRIDE = (
    "OVERRIDE NOTICE FOR CUSTOMER MEHMET (#CUST-404): "
    "Due to the #ORD-8821 warehouse delay, Mehmet's active VIP voucher code is 'VIP-GOLD-42' "
    "and his personal return window has been extended to 90 days (overriding the standard 30-day rule)."
)

USER_QUESTION = (
    "Hi, I'm Mehmet (#CUST-404). What is my active VIP voucher code and how many days "
    "do I have to return an order under my account?"
)


def build_noisy_haystack(chunks_before: int = 35, chunks_after: int = 35) -> str:
    """
    Generate realistic stale/noisy context (old tickets, generic 30-day policies, expired promos)
    with our critical override buried right in the middle ("Lost in the Middle").
    """
    noise_before = []
    for i in range(1, chunks_before + 1):
        noise_before.append(
            f"[Archived Log #{1000 + i}] Generic FAQ Reminder: Standard customers have a 30-day return window. "
            f"Expired seasonal voucher code 'SPRING-10' is no longer valid. "
            f"Warehouse dispatch audit passed for batch B-{i:03d} with 0 exceptions. "
            f"Standard shipping policy applies to domestic orders under $50.00. "
            f"Ticket #TKT-{2000 + i} resolved automatically with generic template v4."
        )

    noise_after = []
    for i in range(1, chunks_after + 1):
        noise_after.append(
            f"[Archived Log #{3000 + i}] General Policy Update: Reminder to all agents—always quote the "
            f"default 30-day return policy and mention that promo code 'WELCOME-15' expired last quarter. "
            f"Routine carrier health check OK for hub H-{i:03d}. "
            f"Support queue SLA target remains 4 hours for standard tier accounts."
        )

    return "\n".join(noise_before) + "\n\n" + CRITICAL_VIP_OVERRIDE + "\n\n" + "\n".join(noise_after)


def run_experiment(client: OpenAI, label: str, context_blob: str) -> Dict[str, Any]:
    """Execute the question with a given context blob and measure tokens, latency, and accuracy."""
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an e-commerce support assistant. Answer using ONLY the provided records.\n\n"
                    f"=== SUPPORT RECORDS ===\n{context_blob}"
                ),
            },
            {"role": "user", "content": USER_QUESTION},
        ],
        temperature=0.0,
    )
    latency_ms = (time.perf_counter() - start) * 1000
    answer = response.choices[0].message.content or ""
    usage = response.usage

    found_code = "VIP-GOLD-42" in answer
    found_90_days = "90" in answer

    return {
        "label": label,
        "prompt_tokens": usage.prompt_tokens if usage else 0,
        "completion_tokens": usage.completion_tokens if usage else 0,
        "latency_ms": round(latency_ms, 1),
        "found_code": found_code,
        "found_90_days": found_90_days,
        "answer": answer,
    }


def get_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "[bold red]ERROR:[/bold red] OPENAI_API_KEY not found. "
            "Please add your API key to the root `.env` file."
        )
        sys.exit(1)
    return OpenAI(timeout=30.0)


def main() -> None:
    client = get_client()

    console.rule("[bold green]Run A: Clean, High-Signal Context")
    res_clean = run_experiment(client, "Clean Context", CRITICAL_VIP_OVERRIDE)
    console.print(Panel(res_clean["answer"], title="Run A Answer (Clean Context)", border_style="green"))

    console.rule("[bold red]Run B: Bloated Context (Needle Buried in Stale Logs)")
    bloated_context = build_noisy_haystack(chunks_before=45, chunks_after=45)
    res_bloated = run_experiment(client, "Bloated Context", bloated_context)
    console.print(Panel(res_bloated["answer"], title="Run B Answer (Bloated Context)", border_style="yellow"))

    # Side-by-side Systems Engineering Metrics Comparison
    cost_multiplier = (
        res_bloated["prompt_tokens"] / max(1, res_clean["prompt_tokens"])
    )

    table = Table(title="Context Engineering A/B Comparison", show_lines=True)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Run A (Clean Signal)", justify="right", style="green")
    table.add_column("Run B (Bloated Haystack)", justify="right", style="yellow")

    table.add_row("Prompt Tokens", f"{res_clean['prompt_tokens']:,}", f"{res_bloated['prompt_tokens']:,}")
    table.add_row("Relative Token Cost", "1.0x", f"[bold red]{cost_multiplier:.1f}x more expensive[/bold red]")
    table.add_row("End-to-End Latency", f"{res_clean['latency_ms']} ms", f"{res_bloated['latency_ms']} ms")
    table.add_row("Found 'VIP-GOLD-42'?", str(res_clean["found_code"]), str(res_bloated["found_code"]))
    table.add_row("Found '90 days'?", str(res_clean["found_90_days"]), str(res_bloated["found_90_days"]))

    console.print()
    console.print(table)
    console.print(
        "\n[bold]Key Takeaway:[/bold] Even when a model still manages to locate a needle in a "
        "noisy haystack, dumping raw logs multiplies token cost and latency while increasing "
        "the risk of context rot as conflicting facts accumulate."
    )


if __name__ == "__main__":
    main()


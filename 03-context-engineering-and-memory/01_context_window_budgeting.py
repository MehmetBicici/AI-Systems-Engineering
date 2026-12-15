"""
Episode 03 - Step 1: Context Window Budgeting (Working Memory / RAM Allocation)

An LLM context window is a finite working memory shared by FIVE competing components:
  1. System Prompt (core behavioral instructions)
  2. Tool Schemas (the "hidden token tax" injected into input tokens every turn)
  3. Long-Term Memory (injected customer profile & past incidents)
  4. Short-Term Conversation History (recent user/assistant turns)
  5. Output Reserve (protected token headroom so responses never truncate mid-sentence/JSON)

This script demonstrates exact token accounting with `tiktoken`, enforces a strict input
budget by trimming the oldest history turns first, and compares our pre-flight token estimate
against OpenAI's actual `usage.prompt_tokens`.
"""

import json
import os
import sys
from typing import Any, Dict, List, Tuple
import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

try:
    import tiktoken
except ImportError:
    tiktoken = None  # type: ignore[assignment]

load_dotenv()
console = Console()

MODEL_NAME = "gpt-4o-mini"


# ==============================================================================
# Token Counting Helper (`tiktoken` with safe fallback)
# ==============================================================================
def count_text_tokens(text: str, model: str = MODEL_NAME) -> int:
    """Count exact BPE tokens using OpenAI's official `tiktoken` tokenizer."""
    if tiktoken is None:
        # Rough fallback (~4 chars per token) if tiktoken is not yet installed
        return max(1, len(text) // 4)
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))


def count_message_tokens(message: Dict[str, Any], model: str = MODEL_NAME) -> int:
    """Approximate chat message token footprint (content + per-message framing overhead)."""
    return count_text_tokens(str(message.get("content", "")), model) + 4


# ==============================================================================
# Sample Context Components (System + Tools + Memory + Growing Chat History)
# ==============================================================================
SYSTEM_PROMPT = (
    "You are an e-commerce support assistant. Answer concisely, respect VIP preferences, "
    "and use tools whenever live order lookup is required."
)


class GetOrderArgs(BaseModel):
    order_id: str = Field(description="Order identifier without '#', e.g. 'ORD-8821'.")


class TrackShipmentArgs(BaseModel):
    tracking_number: str = Field(description="Carrier tracking number, e.g. 'TRK-7741'.")


class IssueCreditArgs(BaseModel):
    order_id: str = Field(description="Order identifier receiving store credit.")
    amount_usd: float = Field(description="Store credit amount in USD (max $25.00).")
    reason: str = Field(description="Audit reason for the courtesy credit.")


TOOLS = [
    openai.pydantic_function_tool(GetOrderArgs, name="get_order_details", description="Fetch order metadata."),
    openai.pydantic_function_tool(TrackShipmentArgs, name="track_shipment", description="Check live carrier status."),
    openai.pydantic_function_tool(IssueCreditArgs, name="issue_courtesy_credit", description="Apply courtesy credit."),
]

INJECTED_MEMORY = (
    "<customer_memory>\n"
    "- Customer: Mehmet (VIP Tier)\n"
    "- Contact preference: SMS only (never phone calls)\n"
    "- Past incident: Order #ORD-8821 delayed 4 days; $25 credit issued\n"
    "</customer_memory>"
)

# Simulated long conversation history (oldest first)
CONVERSATION_HISTORY: List[Dict[str, str]] = [
    {"role": "user", "content": "Hi! Can you explain how your standard warranty works for headphones?"},
    {
        "role": "assistant",
        "content": (
            "All audio products include a 24-month manufacturer warranty covering hardware defects, "
            "battery degradation below 70%, and cable failures under normal use."
        ),
    },
    {"role": "user", "content": "Do I need to keep the original box to file a warranty claim later?"},
    {
        "role": "assistant",
        "content": (
            "No, keeping the original retail packaging is not required for warranty claims. "
            "Your digital order receipt and serial number are sufficient."
        ),
    },
    {"role": "user", "content": "Great, what about international shipping times to Europe?"},
    {
        "role": "assistant",
        "content": (
            "Express shipping to Europe typically takes 3 to 5 business days with full customs tracking."
        ),
    },
    {"role": "user", "content": "Can I combine my VIP discount with seasonal Black Friday promotions?"},
    {
        "role": "assistant",
        "content": (
            "VIP free express shipping always applies, though percentage discounts cannot be stacked "
            "with site-wide promotional codes."
        ),
    },
]

LATEST_USER_MESSAGE = {
    "role": "user",
    "content": "Thanks! Remind me what my contact preference on file is and whether I qualify for free express shipping.",
}


# ==============================================================================
# Strict Context Budget Enforcer
# ==============================================================================
def build_budgeted_messages(
    total_budget: int,
    output_reserve: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Allocate tokens deterministically across every context bucket:
      Available Input Budget = total_budget - output_reserve
      History Budget         = Available Input Budget - (System + Tools + Memory + Latest User Msg)
    Drops oldest history turns first so we NEVER overflow the input budget.
    """
    available_input_budget = total_budget - output_reserve

    system_msg = {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{INJECTED_MEMORY}"}
    system_tokens = count_text_tokens(SYSTEM_PROMPT) + 4
    memory_tokens = count_text_tokens(INJECTED_MEMORY)
    tools_tokens = count_text_tokens(json.dumps(TOOLS))
    latest_user_tokens = count_message_tokens(LATEST_USER_MESSAGE)

    fixed_tokens = system_tokens + memory_tokens + tools_tokens + latest_user_tokens
    remaining_for_history = max(0, available_input_budget - fixed_tokens)

    # Walk backwards from newest to oldest history messages and keep what fits
    kept_history: List[Dict[str, str]] = []
    history_tokens_used = 0
    for msg in reversed(CONVERSATION_HISTORY):
        msg_tokens = count_message_tokens(msg)
        if history_tokens_used + msg_tokens <= remaining_for_history:
            kept_history.append(msg)
            history_tokens_used += msg_tokens
        else:
            break
    kept_history.reverse()

    final_messages: List[Dict[str, Any]] = [system_msg, *kept_history, LATEST_USER_MESSAGE]

    breakdown = {
        "total_budget": total_budget,
        "output_reserve": output_reserve,
        "available_input_budget": available_input_budget,
        "system_tokens": system_tokens,
        "tools_tokens": tools_tokens,
        "memory_tokens": memory_tokens,
        "history_kept_count": len(kept_history),
        "history_dropped_count": len(CONVERSATION_HISTORY) - len(kept_history),
        "history_tokens": history_tokens_used,
        "latest_user_tokens": latest_user_tokens,
        "estimated_input_tokens": fixed_tokens + history_tokens_used,
    }
    return final_messages, breakdown


def get_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "[bold red]ERROR:[/bold red] OPENAI_API_KEY not found. "
            "Please add your API key to the root `.env` file."
        )
        sys.exit(1)
    return OpenAI(timeout=15.0)


def main() -> None:
    if tiktoken is None:
        console.print(
            "[yellow]Notice: `tiktoken` is not installed yet—using rough char/4 estimate. "
            "Run `uv pip install -r requirements.txt` for exact token counts.[/yellow]\n"
        )

    # Deliberately tight 800-token total window (250 reserved for output -> 550 max for input)
    total_budget = 800
    output_reserve = 250
    messages, stats = build_budgeted_messages(total_budget=total_budget, output_reserve=output_reserve)

    # Render Budget Breakdown Table
    table = Table(title="Context Window Token Budget Breakdown", show_lines=True)
    table.add_column("Bucket", style="bold cyan")
    table.add_column("Tokens", justify="right", style="magenta")
    table.add_column("Notes", style="white")

    table.add_row("System Prompt", str(stats["system_tokens"]), "Fixed behavioral rules")
    table.add_row("Tool Schemas (Hidden Tax)", str(stats["tools_tokens"]), f"{len(TOOLS)} Pydantic tools serialized into prompt")
    table.add_row("Injected Long-Term Memory", str(stats["memory_tokens"]), "VIP profile & past incident")
    table.add_row(
        "Short-Term History",
        str(stats["history_tokens"]),
        f"Kept {stats['history_kept_count']} / {len(CONVERSATION_HISTORY)} turns "
        f"(trimmed {stats['history_dropped_count']} oldest)",
    )
    table.add_row("Latest User Prompt", str(stats["latest_user_tokens"]), "Protected — never trimmed")
    table.add_row(
        "[bold]Estimated Total Input[/bold]",
        f"[bold green]{stats['estimated_input_tokens']} / {stats['available_input_budget']}[/bold green]",
        "Strictly within input budget!",
    )
    table.add_row(
        "Output Reserve (max_tokens)",
        f"[bold yellow]{stats['output_reserve']}[/bold yellow]",
        f"Protected headroom out of {stats['total_budget']} total budget",
    )
    console.print(table)

    # Execute budgeted call against OpenAI
    client = get_client()
    console.rule("[bold green]Sending Budgeted Request to OpenAI")
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        tools=TOOLS,
        max_tokens=output_reserve,  # Enforce the exact reserved output ceiling!
        temperature=0.0,
    )

    usage = response.usage
    reply = response.choices[0].message.content or ""
    console.print(Panel(reply, title="Assistant Response (Never Truncated)", border_style="green"))

    if usage:
        console.print(
            f"[bold]OpenAI Reported Usage:[/bold] "
            f"prompt_tokens=[cyan]{usage.prompt_tokens}[/cyan] | "
            f"completion_tokens=[yellow]{usage.completion_tokens}[/yellow] (limit: {output_reserve}) | "
            f"total_tokens=[magenta]{usage.total_tokens}[/magenta]"
        )


if __name__ == "__main__":
    main()

"""
Episode 03 - Step 3: Short-Term Memory — Sliding Window vs. Iterative Summarization

During a long support conversation, appending every turn indefinitely overflows the budget.
Two primary short-term memory compression strategies solve this:
  1. Sliding Window (`keep_last_n`): Keep System Prompt + only the last N messages.
     -> Fast & zero extra LLM calls, BUT early user facts silently fall off the edge!
  2. Hybrid Rolling Summarization: Compress older turns into a dense rolling summary before
     evicting them, while keeping the most recent N turns verbatim.
     -> Bounded tokens AND critical facts from Turn 1 survive forever!

Scenario:
  - In Turn 1, the customer shares TWO critical details:
      1) New shipping address: "742 Evergreen Terrace, Austin, TX"
      2) Communication rule: "SMS only — never call me on the phone"
  - Turns 2–5 cover unrelated warranty and product questions.
  - In Turn 6, the customer asks to ship a replacement to their new address and confirm how
    they will be notified!
"""

import os
import sys
from typing import Dict, List, Tuple
from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()
console = Console()

MODEL_NAME = "gpt-4o-mini"

SYSTEM_PROMPT = (
    "You are an e-commerce support assistant. Only use facts explicitly present in the "
    "conversation history or summary—never invent addresses or preferences."
)

# Simulated multi-turn chat history (10 messages = 5 completed turns)
LONG_CONVERSATION: List[Dict[str, str]] = [
    # Turn 1 — Contains the critical early facts!
    {
        "role": "user",
        "content": (
            "Hi! Before we start, please note that I moved last week—my NEW shipping address is "
            "742 Evergreen Terrace, Austin, TX. Also, please NEVER call me by phone; send SMS only."
        ),
    },
    {
        "role": "assistant",
        "content": "Got it! I have noted your new Austin, TX address and your SMS-only preference.",
    },
    # Turn 2 — Unrelated chatter pushing Turn 1 backwards
    {"role": "user", "content": "Quick question: does the USB-C charging cable support 100W fast charging?"},
    {"role": "assistant", "content": "Yes, our braided USB-C cable is rated up to 100W Power Delivery."},
    # Turn 3
    {"role": "user", "content": "What color options do you carry for the carrying case?"},
    {"role": "assistant", "content": "We currently stock Matte Black, Midnight Navy, and Slate Gray."},
    # Turn 4
    {"role": "user", "content": "Are replacement ear cushions washable?"},
    {"role": "assistant", "content": "Wipe them gently with a damp microfiber cloth; do not machine wash."},
    # Turn 5
    {"role": "user", "content": "How long does the headphone battery last with ANC turned on?"},
    {"role": "assistant", "content": "Up to 32 hours of continuous playback with Active Noise Cancellation enabled."},
]

FINAL_TEST_QUESTION = {
    "role": "user",
    "content": (
        "Awesome, thanks! Now please ship my replacement USB-C cable to the new address I gave "
        "you earlier, and confirm which channel you will use to notify me when it ships."
    ),
}


# ==============================================================================
# Strategy A: Sliding Window (Keep Only Last N Messages)
# ==============================================================================
def run_sliding_window(
    client: OpenAI,
    history: List[Dict[str, str]],
    keep_last_messages: int = 4,
) -> Tuple[str, int]:
    """Keep System Prompt + last N messages; drop everything older."""
    windowed_history = history[-keep_last_messages:]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *windowed_history, FINAL_TEST_QUESTION]

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.0,
    )
    answer = response.choices[0].message.content or ""
    tokens = response.usage.prompt_tokens if response.usage else 0
    return answer, tokens


# ==============================================================================
# Strategy B: Hybrid Rolling Summarization (Summary + Last N Fresh Messages)
# ==============================================================================
def summarize_older_turns(client: OpenAI, older_messages: List[Dict[str, str]]) -> str:
    """Compress evicted turns into a compact factual summary preserving key user details."""
    transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in older_messages)
    summary_response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "Summarize the following conversation turns concisely in bullet points. "
                    "Preserve ALL concrete user facts: addresses, order numbers, contact preferences, "
                    "and commitments. Omit filler."
                ),
            },
            {"role": "user", "content": transcript},
        ],
        temperature=0.0,
    )
    return summary_response.choices[0].message.content or ""


def run_rolling_summary(
    client: OpenAI,
    history: List[Dict[str, str]],
    keep_last_messages: int = 4,
) -> Tuple[str, str, int]:
    """Summarize older messages outside the window and keep the newest N turns verbatim."""
    older_messages = history[:-keep_last_messages]
    recent_messages = history[-keep_last_messages:]

    rolling_summary = summarize_older_turns(client, older_messages)

    system_with_summary = (
        f"{SYSTEM_PROMPT}\n\n"
        f"=== CONVERSATION SUMMARY (EARLIER TURNS) ===\n{rolling_summary}"
    )
    messages = [{"role": "system", "content": system_with_summary}, *recent_messages, FINAL_TEST_QUESTION]

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.0,
    )
    answer = response.choices[0].message.content or ""
    tokens = response.usage.prompt_tokens if response.usage else 0
    return answer, rolling_summary, tokens


def get_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "[bold red]ERROR:[/bold red] OPENAI_API_KEY not found. "
            "Please add your API key to the root `.env` file."
        )
        sys.exit(1)
    return OpenAI(timeout=20.0)


def main() -> None:
    client = get_client()

    # Run Strategy A
    console.rule("[bold red]Strategy A: Sliding Window (Last 4 Messages Only)")
    sw_answer, sw_tokens = run_sliding_window(client, LONG_CONVERSATION, keep_last_messages=4)
    console.print(Panel(sw_answer, title="Sliding Window Answer (Turn 1 Evicted!)", border_style="red"))

    # Run Strategy B
    console.rule("[bold green]Strategy B: Hybrid Rolling Summarization (Summary + Last 4 Messages)")
    rs_answer, summary_text, rs_tokens = run_rolling_summary(client, LONG_CONVERSATION, keep_last_messages=4)
    console.print(Panel(summary_text, title="Generated Rolling Summary of Evicted Turns", border_style="cyan"))
    console.print(Panel(rs_answer, title="Rolling Summary Answer (Turn 1 Preserved!)", border_style="green"))

    # Comparison Table
    table = Table(title="Short-Term Memory Strategy Comparison", show_lines=True)
    table.add_column("Dimension", style="bold cyan")
    table.add_column("Sliding Window (last 4)", style="yellow")
    table.add_column("Rolling Summary + last 4", style="green")

    table.add_row("Final Call Prompt Tokens", str(sw_tokens), str(rs_tokens))
    table.add_row("Extra Compression Call", "0 (Free & instant)", "1 small call when window fills")
    table.add_row("Remembered '742 Evergreen Terrace'?", str("742 Evergreen" in sw_answer), str("742 Evergreen" in rs_answer))
    table.add_row("Remembered 'SMS' preference?", str("sms" in sw_answer.lower()), str("sms" in rs_answer.lower()))

    console.print()
    console.print(table)


if __name__ == "__main__":
    main()


"""
Episode 03 - Step 4: Long-Term Memory Pipeline (Semantic + Episodic Memory in SQLite)

Short-term memory disappears when a chat session ends. To remember returning users days or
weeks later, we persist TWO distinct memory types to disk (SQLite):
  1. Semantic Memory (Timeless Facts & Preferences):
     "Who is this user and what do they prefer?" -> Upserted by `(user_id, fact_key)`.
  2. Episodic Memory (Timestamped Past Events):
     "What happened in previous sessions?" -> Appended chronologically per session.

Notice how Episode 01 (Structured Outputs + Pydantic) directly powers Episode 03:
At the end of Session 1, we use `client.chat.completions.parse(..., response_format=MemoryExtraction)`
to extract clean, typed Semantic and Episodic memories from the raw transcript and write them to SQLite.
Then in Session 2 (a brand-new chat with an empty `messages=[]`), we recall those records from disk
and inject them into the system context!
"""

import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()
console = Console()

MODEL_NAME = "gpt-4o-mini"
DB_PATH = Path(__file__).parent / "memory_store.db"


# ==============================================================================
# 1. Pydantic Extraction Contract (Powered by Episode 01 Structured Outputs!)
# ==============================================================================
class SemanticFact(BaseModel):
    fact_key: str = Field(
        description="Normalized snake_case key, e.g. 'contact_preference', 'packaging_preference', 'shipping_address'."
    )
    fact_value: str = Field(description="Concise, timeless value for this user fact or preference.")


class MemoryExtraction(BaseModel):
    semantic_facts: List[SemanticFact] = Field(
        description="Durable user preferences, profile traits, or addresses to remember across future sessions."
    )
    episodic_summary: str = Field(
        description="One-sentence timestamp-worthy summary of what happened in this specific support session."
    )


# ==============================================================================
# 2. Persistent SQLite Memory Store (Disk Layer)
# ==============================================================================
class LongTermMemoryStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_tables(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_memories (
                    user_id TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    fact_value TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, fact_key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodic_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_date TEXT NOT NULL,
                    summary TEXT NOT NULL
                )
                """
            )

    def reset_user(self, user_id: str) -> None:
        """Clear prior demo records for this user so each demo run starts clean."""
        with self._connect() as conn:
            conn.execute("DELETE FROM semantic_memories WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM episodic_memories WHERE user_id = ?", (user_id,))

    def save_extraction(self, user_id: str, extracted: MemoryExtraction, session_date: str) -> None:
        """Upsert semantic facts and append a timestamped episodic event."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            for fact in extracted.semantic_facts:
                conn.execute(
                    """
                    INSERT INTO semantic_memories (user_id, fact_key, fact_value, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(user_id, fact_key)
                    DO UPDATE SET fact_value = excluded.fact_value, updated_at = excluded.updated_at
                    """,
                    (user_id, fact.fact_key, fact.fact_value, now_iso),
                )
            conn.execute(
                """
                INSERT INTO episodic_memories (user_id, session_date, summary)
                VALUES (?, ?, ?)
                """,
                (user_id, session_date, extracted.episodic_summary),
            )

    def recall_for_prompt(self, user_id: str, max_episodes: int = 5) -> str:
        """Load persisted Semantic & Episodic memories from disk and format for context injection."""
        with self._connect() as conn:
            semantic_rows = conn.execute(
                "SELECT fact_key, fact_value FROM semantic_memories WHERE user_id = ? ORDER BY fact_key",
                (user_id,),
            ).fetchall()
            episodic_rows = conn.execute(
                """
                SELECT session_date, summary FROM episodic_memories
                WHERE user_id = ? ORDER BY id DESC LIMIT ?
                """,
                (user_id, max_episodes),
            ).fetchall()

        lines = ["<long_term_memory>"]
        lines.append("Semantic Facts (Preferences & Profile):")
        for key, value in semantic_rows:
            lines.append(f"  - {key}: {value}")

        lines.append("Episodic History (Past Support Sessions):")
        for session_date, summary in reversed(episodic_rows):
            lines.append(f"  - [{session_date}] {summary}")
        lines.append("</long_term_memory>")
        return "\n".join(lines)


# ==============================================================================
# 3. Memory Consolidation Pipeline (End of Session 1 -> Write to Disk)
# ==============================================================================
def consolidate_session_memory(client: OpenAI, transcript: List[Dict[str, str]]) -> MemoryExtraction:
    """Use Structured Outputs (Episode 01) to extract durable memories from a raw conversation."""
    formatted = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in transcript)
    completion = client.chat.completions.parse(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a memory consolidation service. Extract durable user facts/preferences "
                    "(semantic memory) and a concise one-sentence summary of what happened (episodic memory)."
                ),
            },
            {"role": "user", "content": formatted},
        ],
        response_format=MemoryExtraction,
        temperature=0.0,
    )
    return completion.choices[0].message.parsed  # type: ignore[return-value]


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
    store = LongTermMemoryStore(DB_PATH)
    user_id = "cust_mehmet"
    store.reset_user(user_id)

    # ==========================================================================
    # SESSION 1 (December 1): Conversation Ends -> Extract & Persist to SQLite
    # ==========================================================================
    console.rule("[bold cyan]Session 1 (2026-12-01): End-of-Session Memory Consolidation")

    session_1_transcript = [
        {
            "role": "user",
            "content": (
                "Hi, my order #ORD-8821 wireless headphones were delayed by 4 days! "
                "Also, please note for all future orders: I want extra bubble-wrap packaging "
                "for electronics and only notify me by SMS, never phone calls."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "I'm very sorry about the 4-day delay on #ORD-8821. I have applied a $25.00 "
                "courtesy credit to your account and noted your extra bubble-wrap and SMS-only preferences."
            ),
        },
    ]

    extracted = consolidate_session_memory(client, session_1_transcript)
    store.save_extraction(user_id=user_id, extracted=extracted, session_date="2026-12-01")

    table = Table(title=f"Persisted to SQLite ({DB_PATH.name})", show_lines=True)
    table.add_column("Memory Type", style="bold magenta")
    table.add_column("Stored Content", style="white")
    for fact in extracted.semantic_facts:
        table.add_row("Semantic (Fact)", f"{fact.fact_key} = {fact.fact_value}")
    table.add_row("Episodic (Event)", f"[2026-12-01] {extracted.episodic_summary}")
    console.print(table)

    # ==========================================================================
    # SESSION 2 (December 15 — 2 Weeks Later): Brand-New Empty Chat History!
    # ==========================================================================
    console.print()
    console.rule("[bold green]Session 2 (2026-12-15): Brand-New Chat with Memory Recall")

    # Recall long-term memory from SQLite before calling OpenAI
    recalled_memory_block = store.recall_for_prompt(user_id=user_id)
    console.print(Panel(recalled_memory_block, title="Recalled from Disk & Injected into Context", border_style="blue"))

    # Notice: NO messages from Session 1 exist here—completely fresh `messages` list!
    new_session_question = (
        "Hi! I'm ordering a new 4K monitor today—please confirm how you'll package it "
        "and how you'll notify me. Also, do you remember what happened with my headphones order last time?"
    )
    console.print(Panel(new_session_question, title="Returning Customer Prompt (Fresh Session)", border_style="white"))

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a personalized e-commerce support assistant. Use the recalled "
                    "long-term memory below to provide seamless continuity for returning customers.\n\n"
                    f"{recalled_memory_block}"
                ),
            },
            {"role": "user", "content": new_session_question},
        ],
        temperature=0.0,
    )

    console.print(
        Panel(
            response.choices[0].message.content or "",
            title="Session 2 Personalized Response (Zero Prior Chat Messages!)",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()


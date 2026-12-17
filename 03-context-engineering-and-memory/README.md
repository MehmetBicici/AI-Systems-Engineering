# Episode 03 · Context Engineering & Memory Architecture

[![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch%20Episode%2003-FF0000?style=flat-square&logo=youtube&logoColor=white)](https://youtu.be/7bwTyf143do)

> **Layer 1: Core Interface & Determinism**  
> *Managing the LLM's working memory (Context Window) and persistent memory (Disk) so accuracy stays high and token costs stay bounded.*

## Real-World Scenario: Long-Running & Returning E-Commerce Customer Support

Completing Layer 1 on top of our e-commerce support domain, this episode solves two problems introduced in Episodes 01 and 02:
1. **Unbounded Context Growth:** Multi-turn chats and verbose tool outputs rapidly fill the context window, driving up latency, cost, and attention degradation (*context rot*).
2. **Stateless Amnesia:** LLMs forget everything the moment a session ends. Returning VIP customers expect the system to remember their shipping preferences, communication rules, and past order incidents across separate sessions.

## Architectural Flow (Working Memory vs. Persistent Store)

```mermaid
flowchart TB
    subgraph RAM["Working Memory (Context Window Budget)"]
        direction LR
        SYS["System + Tool Schemas"] ~~~ LTM_IN["Injected Long-Term Memory"] ~~~ STM["Short-Term Memory (Summary + Recent N)"]
    end

    subgraph DISK["Persistent Store (SQLite)"]
        direction LR
        SEM["Semantic Memory (Facts & Preferences)"] ~~~ EPI["Episodic Memory (Timestamped Events)"]
    end

    DISK -- "Recall at Session Start" --> LTM_IN
    STM -- "Extract via Pydantic & Persist" --> DISK
```

## Files & Presentation Order

| File | Focus |
| :--- | :--- |
| `01_context_window_budgeting.py` | Measuring exact token budgets with `tiktoken` across System, Tool Schemas, Memory, Chat History, and Output Reserve. |
| `02_context_rot_demo.py` | Live A/B experiment comparing a focused context against a noisy, bloated context (*Lost in the Middle*, cost, and latency impact). |
| `03_short_term_memory.py` | Comparing **Sliding Window** vs. **Iterative Rolling Summarization** on a multi-turn conversation where early user preferences matter. |
| `04_long_term_memory_pipeline.py` | Extracting **Semantic** (facts/preferences) and **Episodic** (past events) memories with Pydantic Structured Outputs into SQLite and recalling them in a brand-new session. |

## Running the Examples

Install the updated dependencies (`tiktoken` was added to the root `requirements.txt`), ensure `OPENAI_API_KEY` is set in the root `.env`, then run:

```bash
source .venv/bin/activate
uv pip install -r requirements.txt

cd 03-context-engineering-and-memory

python 01_context_window_budgeting.py
python 02_context_rot_demo.py
python 03_short_term_memory.py
python 04_long_term_memory_pipeline.py
```

---

## Example Execution Outputs

<details open>
<summary><b>01_context_window_budgeting.py</b> — Exact Token Budget Allocation & History Trimming</summary>

````text
                         Context Window Token Budget Breakdown
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Bucket                      ┃    Tokens ┃ Notes                                     ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ System Prompt               │        31 │ Fixed behavioral rules                    │
├─────────────────────────────┼───────────┼───────────────────────────────────────────┤
│ Tool Schemas (Hidden Tax)   │       369 │ 3 Pydantic tools serialized into prompt   │
├─────────────────────────────┼───────────┼───────────────────────────────────────────┤
│ Injected Long-Term Memory   │        47 │ VIP profile & past incident               │
├─────────────────────────────┼───────────┼───────────────────────────────────────────┤
│ Short-Term History          │        75 │ Kept 4 / 8 turns (trimmed 4 oldest)       │
├─────────────────────────────┼───────────┼───────────────────────────────────────────┤
│ Latest User Prompt          │        25 │ Protected — never trimmed                 │
├─────────────────────────────┼───────────┼───────────────────────────────────────────┤
│ Estimated Total Input       │ 547 / 550 │ Strictly within input budget!             │
├─────────────────────────────┼───────────┼───────────────────────────────────────────┤
│ Output Reserve (max_tokens) │       250 │ Protected headroom out of 800 total       │
│                             │           │ budget                                    │
└─────────────────────────────┴───────────┴───────────────────────────────────────────┘
───────────────────────── Sending Budgeted Request to OpenAI ──────────────────────────

╭─────────────────────── Assistant Response (Never Truncated) ────────────────────────╮
│ Your contact preference is SMS only. As a VIP member, you qualify for free express  │
│ shipping on all orders.                                                             │
╰─────────────────────────────────────────────────────────────────────────────────────╯
OpenAI Reported Usage: prompt_tokens=357 | completion_tokens=23 (limit: 250) |
total_tokens=380
````

</details>

<details>
<summary><b>02_context_rot_demo.py</b> — Clean Signal vs. Bloated Haystack (51.7x Token Overhead)</summary>

````text
────────────────────────── Run A: Clean, High-Signal Context ──────────────────────────
╭─────────────────────────── Run A Answer (Clean Context) ────────────────────────────╮
│ Your active VIP voucher code is 'VIP-GOLD-42' and you have 90 days to return an     │
│ order under your account.                                                           │
╰─────────────────────────────────────────────────────────────────────────────────────╯
──────────────── Run B: Bloated Context (Needle Buried in Stale Logs) ─────────────────
╭────────────────────────── Run B Answer (Bloated Context) ───────────────────────────╮
│ Your active VIP voucher code is 'VIP-GOLD-42' and your personal return window has   │
│ been extended to 90 days.                                                           │
╰─────────────────────────────────────────────────────────────────────────────────────╯

                    Context Engineering A/B Comparison
┏━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Metric               ┃ Run A (Clean Signal) ┃ Run B (Bloated Haystack) ┃
┡━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ Prompt Tokens        │                  126 │                    6,516 │
├──────────────────────┼──────────────────────┼──────────────────────────┤
│ Relative Token Cost  │                 1.0x │     51.7x more expensive │
├──────────────────────┼──────────────────────┼──────────────────────────┤
│ End-to-End Latency   │            1910.9 ms │                1379.9 ms │
├──────────────────────┼──────────────────────┼──────────────────────────┤
│ Found 'VIP-GOLD-42'? │                 True │                     True │
├──────────────────────┼──────────────────────┼──────────────────────────┤
│ Found '90 days'?     │                 True │                     True │
└──────────────────────┴──────────────────────┴──────────────────────────┘

Key Takeaway: Even when a model still manages to locate a needle in a noisy haystack,
dumping raw logs multiplies token cost and latency while increasing the risk of context
rot as conflicting facts accumulate.
````

</details>

<details>
<summary><b>03_short_term_memory.py</b> — Sliding Window (Amnesia) vs. Rolling Summarization (Preserved Facts)</summary>

````text
────────────────── Strategy A: Sliding Window (Last 4 Messages Only) ──────────────────
╭────────────────────── Sliding Window Answer (Turn 1 Evicted!) ──────────────────────╮
│ I don't have access to previous conversations or addresses. Please provide the new  │
│ address again, and I can assist you further.                                        │
╰─────────────────────────────────────────────────────────────────────────────────────╯
──────── Strategy B: Hybrid Rolling Summarization (Summary + Last 4 Messages) ─────────
╭──────────────────── Generated Rolling Summary of Evicted Turns ─────────────────────╮
│ - User's new shipping address: 742 Evergreen Terrace, Austin, TX.                   │
│ - User prefers SMS communication only; no phone calls.                              │
│ - USB-C charging cable supports 100W fast charging.                                 │
│ - Carrying case color options: Matte Black, Midnight Navy, Slate Gray.              │
╰─────────────────────────────────────────────────────────────────────────────────────╯
╭──────────────────── Rolling Summary Answer (Turn 1 Preserved!) ─────────────────────╮
│ I will ship your replacement USB-C cable to 742 Evergreen Terrace, Austin, TX. You  │
│ will be notified via SMS when it ships.                                             │
╰─────────────────────────────────────────────────────────────────────────────────────╯

                         Short-Term Memory Strategy Comparison
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Dimension                   ┃ Sliding Window (last 4) ┃ Rolling Summary + last 4    ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ Final Call Prompt Tokens    │ 135                     │ 204                         │
├─────────────────────────────┼─────────────────────────┼─────────────────────────────┤
│ Extra Compression Call      │ 0 (Free & instant)      │ 1 small call when window    │
│                             │                         │ fills                       │
├─────────────────────────────┼─────────────────────────┼─────────────────────────────┤
│ Remembered '742 Evergreen   │ False                   │ True                        │
│ Terrace'?                   │                         │                             │
├─────────────────────────────┼─────────────────────────┼─────────────────────────────┤
│ Remembered 'SMS'            │ False                   │ True                        │
│ preference?                 │                         │                             │
└─────────────────────────────┴─────────────────────────┴─────────────────────────────┘
````

</details>

<details>
<summary><b>04_long_term_memory_pipeline.py</b> — Cross-Session Semantic & Episodic Recall via SQLite + Pydantic</summary>

````text
───────────── Session 1 (2026-12-01): End-of-Session Memory Consolidation ─────────────
                         Persisted to SQLite (memory_store.db)
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Memory Type      ┃ Stored Content                                                   ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ Semantic (Fact)  │ packaging_preference = extra bubble-wrap for electronics         │
├──────────────────┼──────────────────────────────────────────────────────────────────┤
│ Semantic (Fact)  │ contact_preference = SMS only, no phone calls                    │
├──────────────────┼──────────────────────────────────────────────────────────────────┤
│ Episodic (Event) │ [2026-12-01] The user reported a 4-day delay on order #ORD-8821  │
│                  │ and specified preferences for future orders regarding packaging  │
│                  │ and contact method.                                              │
└──────────────────┴──────────────────────────────────────────────────────────────────┘

────────────── Session 2 (2026-12-15): Brand-New Chat with Memory Recall ──────────────
╭──────────────────── Recalled from Disk & Injected into Context ─────────────────────╮
│ <long_term_memory>                                                                  │
│ Semantic Facts (Preferences & Profile):                                             │
│   - contact_preference: SMS only, no phone calls                                    │
│   - packaging_preference: extra bubble-wrap for electronics                         │
│ Episodic History (Past Support Sessions):                                           │
│   - [2026-12-01] The user reported a 4-day delay on order #ORD-8821 and specified   │
│ preferences for future orders regarding packaging and contact method.               │
│ </long_term_memory>                                                                 │
╰─────────────────────────────────────────────────────────────────────────────────────╯
╭───────────────────── Returning Customer Prompt (Fresh Session) ─────────────────────╮
│ Hi! I'm ordering a new 4K monitor today—please confirm how you'll package it and    │
│ how you'll notify me. Also, do you remember what happened with my headphones order  │
│ last time?                                                                          │
╰─────────────────────────────────────────────────────────────────────────────────────╯
╭──────────── Session 2 Personalized Response (Zero Prior Chat Messages!) ────────────╮
│ Hi there! For your new 4K monitor, we'll package it with extra bubble-wrap to       │
│ ensure it arrives safely, as per your preference. We'll also notify you via SMS,    │
│ since you prefer that method of communication.                                      │
│                                                                                     │
│ Regarding your previous order for headphones, there was a 4-day delay on order      │
│ #ORD-8821. If you have any concerns or need assistance with your new order, feel    │
│ free to let me know!                                                                │
╰─────────────────────────────────────────────────────────────────────────────────────╯
````

</details>


# Episode 02 · Function / Tool Calling & Execution Loop

[![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch%20Episode%2002-FF0000?style=flat-square&logo=youtube&logoColor=white)](https://youtu.be/QprMJFPe86U)

> **Layer 1: Core Interface & Determinism**  
> *Connecting a deterministic LLM interface to real backend functions, databases, and external APIs.*

## Real-World Scenario: E-Commerce Order Lookup, Tracking & Courtesy Credits

Building directly on Episode 01's support domain, this episode upgrades our isolated model into an **action-capable support backend**. Instead of relying on order totals pasted manually into prompts, the system exposes controlled tools (`get_order_details`, `track_shipment`, `issue_courtesy_credit`) so the model can request live order metadata, inspect carrier delays, and issue policy-compliant courtesy credits—while our Python backend retains 100% control over execution, error handling, and timeouts.

## Architectural Flow

```mermaid
sequenceDiagram
    participant U as Customer
    participant B as Python Backend (Execution Loop)
    participant M as OpenAI (LLM)
    participant S as Orders DB / Carrier API

    U->>B: "Where is order #ORD-8821?"
    B->>M: Messages + Strict Tool Schemas
    M-->>B: Tool Call Intent (JSON name + arguments)
    Note over M,S: The LLM never executes code or touches the DB!
    B->>S: Execute Python function (with timeout + try/except)
    S-->>B: Result or Structured Error JSON
    B->>M: Append role="tool" message & continue loop
    M-->>B: Final Customer Response (finish_reason="stop")
    B->>U: Verified Answer
```

## Files & Presentation Order

| File | Focus |
| :--- | :--- |
| `01_intent_vs_execution.py` | Proving that the LLM only emits a JSON **intent** (`tool_calls`) while your Python code performs actual execution. |
| `02_tool_schemas_and_registry.py` | Compiling Pydantic models into strict tool schemas (`pydantic_function_tool`), building a clean `TOOL_REGISTRY`, and handling parallel tool calls. |
| `03_backend_execution_loop.py` | Implementing the multi-step `while` execution loop (`max_iterations` guarded) across chained tool dependencies. |
| `04_timeouts_and_error_feedback.py` | Feeding tool exceptions back to the model for self-correction and enforcing strict non-blocking per-tool timeouts (`1.5s`). |

## Running the Examples

Ensure `OPENAI_API_KEY` is configured in the root `.env` file and your virtual environment is active:

```bash
cd 02-tool-calling-and-execution-loop

python 01_intent_vs_execution.py
python 02_tool_schemas_and_registry.py
python 03_backend_execution_loop.py
python 04_timeouts_and_error_feedback.py
```


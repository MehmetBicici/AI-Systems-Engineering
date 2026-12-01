# Episode 01 · Structured Outputs & Schema Enforcement

[![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch%20Episode%2001-FF0000?style=flat-square&logo=youtube&logoColor=white)](https://youtu.be/-cWceqfRtgQ)

> **Layer 1: Core Interface & Determinism**  
> *Turning a single probabilistic LLM call into a reliable, predictable software component.*

## Real-World Scenario: E-Commerce Support & Refund Triage

All four steps in this episode build upon a single backend scenario: an **automated e-commerce customer support & refund decision engine**. The service ingests free-form customer complaints (duplicate card charges, shattered deliveries, shipping delays) and must output a strictly typed decision that downstream billing and ticketing systems can execute safely—while enforcing company policies such as a **$500.00 automated refund cap**, shipping-delay courtesy limits, and safe human escalation when validation or upstream services fail.

## Architectural Flow

```mermaid
flowchart LR
    A["Raw Input"] --> B["Gate 1: Constrained Decoding (Strict JSON Schema)"]
    B --> C{"Gate 2: Pydantic Domain Validation"}
    C -- "Valid" --> D["Typed Python Object"]
    C -- "ValidationError (Retry)" --> E["Error Feedback Loop"]
    E --> B
    C -- "Exhausted / API Error" --> F["Fallback (Escalation / Safe Default)"]
```

## Files & Presentation Order

Run the scripts in numerical order to follow the engineering progression from naive prompting to a fault-tolerant production pipeline:

| File | Focus |
| :--- | :--- |
| `01_problem_unstructured.py` | Why raw prompt engineering and legacy `json_object` mode fail in backend pipelines. |
| `02_constrained_decoding.py` | **Gate 1:** Enforcing structure with OpenAI Structured Outputs (`parse`), Pydantic, `Literal` enums, and top-level `reasoning`. |
| `03_schema_enforcement_retry.py` | **Gate 2:** Catching domain/business-rule violations with Pydantic `@model_validator` and feeding errors back to the model for self-correction. |
| `04_production_fallback.py` | End-to-end production service combining timeouts, refusal checks, validation retries, model escalation (`gpt-4o-mini` → `gpt-4o`), and deterministic safe fallback (`needs_human_review=True`). |

## Running the Examples

Ensure `OPENAI_API_KEY` is set in the root `.env` file, then run:

```bash
cd 01-structured-outputs-and-schema-enforcement

python 01_problem_unstructured.py
python 02_constrained_decoding.py
python 03_schema_enforcement_retry.py
python 04_production_fallback.py
```

---

## Example Execution Outputs

<details open>
<summary><b>01_problem_unstructured.py</b> — Prompt-Only Crash & Legacy JSON Mode Schema Drift</summary>

````text
───────────────────────────────────── Level 1: Prompt-Only JSON Request ──────────────────────────────────────
╭───────────────────────────────────────────── Raw Model Output ─────────────────────────────────────────────╮
│ ```json                                                                                                    │
│ {                                                                                                          │
│   "urgency": "high",                                                                                       │
│   "amount": 1200.00                                                                                        │
│ }                                                                                                          │
│ ```                                                                                                        │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
json.loads() CRASHED (JSONDecodeError): Expecting value: line 1 column 1 (char 0)
-> Any conversational text or ```json fence immediately breaks the parser.

─────────────────────────────── Level 2: Legacy JSON Mode (type='json_object') ───────────────────────────────
╭─────────────────────────────── JSON Mode Output (Syntactically Valid JSON) ────────────────────────────────╮
│ {                                                                                                          │
│   "customer_issue": {                                                                                      │
│     "order_number": "ORD-8821",                                                                            │
│     "charge_amount": 1200.00,                                                                              │
│     "issue_type": "duplicate charge",                                                                      │
│     "requested_action": "refund"                                                                           │
│   },                                                                                                       │
│   "urgency": "high",                                                                                       │
│   "customer_sentiment": "frustrated"                                                                       │
│ }                                                                                                          │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
Expected Schema Keys : {'amount', 'priority'}
Actual Returned Keys : {'customer_issue', 'customer_sentiment', 'urgency'}

SCHEMA DRIFT DETECTED! Even though the JSON syntax is valid, field names and value types are unconstrained,
breaking downstream automation.
````

</details>

<details>
<summary><b>02_constrained_decoding.py</b> — Gate 1: Strict JSON Schema, Reasoning-First & Downstream Automation</summary>

````text
──────────────────────────────────── JSON Schema Generated from Pydantic ─────────────────────────────────────
{
  "properties": {
    "reasoning": {
      "description": "Brief technical and financial analysis of the issue before making decisions.",
      "title": "Reasoning",
      "type": "string"
    },
    "category": {
      "description": "Primary support ticket category.",
      "enum": [
        "billing",
        "defective_product",
        "shipping",
        "account"
      ],
      "title": "Category",
      "type": "string"
    },
    "priority": {
      "description": "Urgency level of the support request.",
      "enum": [
        "low",
        "medium",
        "high"
      ],
      "title": "Priority",
      "type": "string"
    },
    "disputed_amount_usd": {
      "description": "Disputed monetary amount in USD mentioned by the customer, or 0.0 if none.",
      "title": "Disputed Amount Usd",
      "type": "number"
    },
    "requires_immediate_action": {
      "description": "Whether an on-call specialist must intervene immediately.",
      "title": "Requires Immediate Action",
      "type": "boolean"
    }
  },
  "required": [
    "reasoning",
    "category",
    "priority",
    "disputed_amount_usd",
    "requires_immediate_action"
  ],
  "title": "SupportTicketAnalysis",
  "type": "object"
}
────────────────────────────────── Gate 1: OpenAI Constrained Decoding Call ──────────────────────────────────
╭───────────────────────────── Parsed Pydantic Instance (SupportTicketAnalysis) ─────────────────────────────╮
│ Type: SupportTicketAnalysis                                                                                │
│ Reasoning (Generated First): The customer has reported a duplicate charge for their order of wireless      │
│ headphones. Since the order total is $1,200.00 and they see two charges of the same amount, this indicates │
│ a potential billing error. Immediate action is required to investigate the transaction and reverse the     │
│ duplicate charge to maintain customer satisfaction and trust.                                              │
│ Category: billing                                                                                          │
│ Priority: high                                                                                             │
│ Disputed Amount: $1,200.00                                                                                 │
│ Immediate Action: True                                                                                     │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
─────────────────────────────────────── Downstream Backend Automation ────────────────────────────────────────
[ALERT] Paging on-call billing team on Slack! (Category: billing | Disputed: $1,200.00)
````

</details>

<details>
<summary><b>03_schema_enforcement_retry.py</b> — Gate 2: Pydantic Business-Rule Violation & Self-Correction Retry</summary>

````text
╭───────────────────────────────────────── Incoming Support Ticket ──────────────────────────────────────────╮
│ Order ID: #ORD-9042 | Order Total: $1200.00                                                                │
│ Customer Message: 'The $1,200 studio headphones I ordered arrived completely shattered out of the box!     │
│ They are unusable—I demand a full $1,200 refund immediately!'                                              │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
─────────────────────────────────────────────── Attempt 1 of 3 ───────────────────────────────────────────────
╭─────────────────────────── Gate 1 Output — Structurally Valid JSON (Attempt 1) ────────────────────────────╮
│ {"reasoning":"The customer received a damaged product (shattered headphones) which renders the item        │
│ unusable. According to standard refund policies for damaged goods, the customer is entitled to a full      │
│ refund. The order total is $1200.00, and since the item was received in a non-functional state, the refund │
│ request is valid and should be processed without the need for further                                      │
│ investigation.","order_total_usd":1200,"priority":"high","approved_refund_usd":1200,"escalate_to_human":fa │
│ lse,"customer_reply":"We're sorry to hear that your headphones arrived damaged. We will process a full     │
│ refund of $1,200 for your order immediately."}                                                             │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭────────────────────────── ✗ Gate 2 Rejected Output (ValidationError - Attempt 1) ──────────────────────────╮
│ Value error, Company policy violation: Maximum automated refund is $500.00 (got $1200.00). Cap             │
│ `approved_refund_usd` at $500.00, set `escalate_to_human=True`, and set `priority='high'` so a specialist  │
│ can review the remaining balance.                                                                          │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
↺ Feeding validation error back to the model for retry...

─────────────────────────────────────────────── Attempt 2 of 3 ───────────────────────────────────────────────
╭─────────────────────────── Gate 1 Output — Structurally Valid JSON (Attempt 2) ────────────────────────────╮
│ {"reasoning":"The customer received a damaged product (shattered headphones) which renders the item        │
│ unusable. According to company policy, the maximum automated refund amount is $500.00. Therefore, I will   │
│ approve a refund of $500.00 and escalate the remaining balance of $700.00 to a human specialist for        │
│ further review. This ensures compliance with company policy while addressing the customer's                │
│ issue.","order_total_usd":1200,"priority":"high","approved_refund_usd":500,"escalate_to_human":true,"custo │
│ mer_reply":"We're sorry to hear that your headphones arrived damaged. We will process a refund of $500 for │
│ your order immediately, and a specialist will review the remaining balance."}                              │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
✓ Gate 2 (Pydantic Business Rules) PASSED on Attempt 2!

╭───────────────────────────── Final Enforced Decision (EnforcedRefundDecision) ─────────────────────────────╮
│ Reasoning: The customer received a damaged product (shattered headphones) which renders the item unusable. │
│ According to company policy, the maximum automated refund amount is $500.00. Therefore, I will approve a   │
│ refund of $500.00 and escalate the remaining balance of $700.00 to a human specialist for further review.  │
│ This ensures compliance with company policy while addressing the customer's issue.                         │
│ Order Total: $1,200.00                                                                                     │
│ Approved Auto-Refund: $500.00                                                                              │
│ Priority: high                                                                                             │
│ Escalate to Human: True                                                                                    │
│ Customer Reply: We're sorry to hear that your headphones arrived damaged. We will process a refund of $500 │
│ for your order immediately, and a specialist will review the remaining balance.                            │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
````

</details>

<details>
<summary><b>04_production_fallback.py</b> — Model Escalation (gpt-4o-mini → gpt-4o) & Deterministic Safe Fallback</summary>

````text
────────────────────────────────── Scenario A: Standard Production Traffic ───────────────────────────────────
  -> Calling `gpt-4o-mini` (Attempt 1/2)...
╭──────────────────────────────── Scenario A Result (ProductionTriageResult) ────────────────────────────────╮
│ {                                                                                                          │
│   "status": "ai_resolved",                                                                                 │
│   "model_used": "gpt-4o-mini",                                                                             │
│   "attempts_made": 1,                                                                                      │
│   "needs_human_review": false,                                                                             │
│   "category": "shipping",                                                                                  │
│   "priority": "medium",                                                                                    │
│   "approved_refund_usd": 0.0,                                                                              │
│   "customer_reply": "Thank you for reaching out regarding your order #ORD-301. I understand your concern   │
│ about the delay at the local depot. However, since the package is only two days delayed, we are unable to  │
│ issue a full refund at this time. Please allow a little more time for the package to be delivered. If it   │
│ does not arrive within the next few days, please let us know and we can further assist you.",              │
│   "fallback_reason": null                                                                                  │
│ }                                                                                                          │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

──────────────────────────── Scenario B: Safe Fallback Simulation (Zero Downtime) ────────────────────────────
  -> Calling `gpt-4o-mini` (Attempt 1/2)...
  ✗ Validation failed (gpt-4o-mini): Simulated upstream accounting ledger conflict!
  -> Calling `gpt-4o-mini` (Attempt 2/2)...
  ✗ Validation failed (gpt-4o-mini): Simulated upstream accounting ledger conflict!
! Primary model (`gpt-4o-mini`) exhausted retries. Escalating to `gpt-4o`...
  -> Calling `gpt-4o` (Attempt 1/1)...
  ✗ Validation failed (gpt-4o): Simulated upstream accounting ledger conflict!
! Escalated model also failed validation or encountered an API error. Activating deterministic Safe Fallback!
╭─────────────────────────── Scenario B Result — Gracefully Routed to Human Queue ───────────────────────────╮
│ {                                                                                                          │
│   "status": "fallback_human_queue",                                                                        │
│   "model_used": "deterministic_fallback",                                                                  │
│   "attempts_made": 3,                                                                                      │
│   "needs_human_review": true,                                                                              │
│   "category": "other",                                                                                     │
│   "priority": "high",                                                                                      │
│   "approved_refund_usd": 0.0,                                                                              │
│   "customer_reply": "We have received your request and routed it directly to a senior support specialist   │
│ for priority review. We will follow up shortly.",                                                          │
│   "fallback_reason": "Simulated upstream accounting ledger conflict!"                                      │
│ }                                                                                                          │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
````

</details>


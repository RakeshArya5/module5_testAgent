# Decision-Making Test Agent

A teaching project for Module 5 of the GenAI & LLM Engineering for Testers course. Students interact with an AI agent that analyses software requirements, looks up historical defect data, and produces a structured test strategy using the OpenAI function-calling API.

---

## File Structure

```
module5_testagent/
├── main.py          Entry point — run this to start the agent
├── agent.py         Core agent loop (OBSERVE → DECIDE → ACT → RESPOND)
├── memory.py        Conversation history manager (OpenAI message format)
├── guardrails.py    RetryManager class and output validation function
├── tools.py         Mock tool functions + TOOL_REGISTRY the agent calls
├── requirements.txt Python dependencies
└── .env             Your OpenAI API key (never commit this)
```

---

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your OpenAI API key

Create a `.env` file in the project root (it is already listed in `.gitignore`):

```
OPENAI_API_KEY=your-openai-api-key-here
```

### 4. Run the agent

```bash
python main.py
```

---

## Example Session

**Input prompt:**

```
Enter a software requirement:
> The user must be able to complete a payment within 30 seconds.
  The system should handle declined cards and show an error message.
  Edge cases include expired cards and zero-value transactions.
```

**Agent internal output (teaching trace):**

```
============================================================
DECISION-MAKING TEST AGENT — starting session
============================================================

[OBSERVE] Requirement received:
  "The user must be able to complete a payment..."

────────────────────────────────────────────────────────────
[DECIDE] Attempt 1 of 3 — calling LLM...

[ACT] LLM requested 2 tool call(s):
  [ACT] Tool called : check_requirement_clarity
        Arguments   : {'requirement': 'The user must be able...'}
        Result      : {"is_clear": true, "clarity_score": 8, ...}

  [ACT] Tool called : get_past_defects
        Arguments   : {'module': 'payment'}
        Result      : {"defect_count": 41, ...}

[DECIDE] Sending tool results back to LLM...

[RESPOND] Agent output (attempt 1):
  RISK AREAS: ...
  WHAT TO TEST FIRST: ...
  PRIORITY RECOMMENDATION: ...

[RESPOND] Validation result: Output is valid. All required sections are present.
[RESPOND] Output accepted. Session complete.
```

**Final formatted result:**

```
============================================================
  FINAL RESULT
============================================================
RISK AREAS:
- Currency conversion rounding (41 past defects in payment module)
- Card validation on retry
- Refund state machine transitions

WHAT TO TEST FIRST:
- End-to-end payment flow with a valid card
- Declined card handling and error message display
- Expired card edge case

PRIORITY RECOMMENDATION:
Focus regression testing on the payment module before release.
Prioritise card validation and declined-card scenarios given
the high historical defect count (41 defects).
============================================================
```

---

## Running individual files

Each file has a `__main__` block so students can explore each layer independently:

```bash
python tools.py        # See mock tool data — no API key needed
python guardrails.py   # See retry logic and validation — no API key needed
python memory.py       # See message history building — no API key needed
python agent.py        # Run the agent on a hardcoded example — requires API key
```

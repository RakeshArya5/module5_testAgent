"""
agent.py — Decision-Making Test Agent main loop.

This is the core of Module 5. It wires together:
  - tools.py       : the functions the agent can call
  - guardrails.py  : retry logic and output validation
  - memory.py      : conversation history management
  - OpenAI API     : the LLM that decides what to do

The agent follows a four-step loop on every iteration:
  OBSERVE  → read the requirement
  DECIDE   → ask the LLM what to do next
  ACT      → execute any tool the LLM requested
  RESPOND  → validate the final answer; retry if incomplete
"""

import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from guardrails import RetryManager, validate_agent_output
from memory import ConversationMemory
from tools import TOOL_REGISTRY

# Load OPENAI_API_KEY from .env before creating the client
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Model to use — gpt-4o-mini is accurate and inexpensive for teaching demos
MODEL = "gpt-4o-mini"

# ---------------------------------------------------------------------------
# System prompt — tells the LLM exactly how to behave
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a Decision-Making Test Agent. When given a software requirement, "
    "you must:\n"
    "1. Check if the requirement is clear using your clarity tool\n"
    "2. Look up past defects for the relevant module\n"
    "3. Based on both, produce a response with exactly these three sections:\n"
    "   RISK AREAS: (list the risks)\n"
    "   WHAT TO TEST FIRST: (specific test priorities)\n"
    "   PRIORITY RECOMMENDATION: (your final recommendation)\n"
    "Always use your tools before answering. Never guess."
)

# ---------------------------------------------------------------------------
# Tool definitions in OpenAI function-calling format.
# These must match the signatures in tools.py exactly.
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_past_defects",
            "description": (
                "Look up historical defect data for a given software module. "
                "Returns defect count, common failure areas, and last failure date."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "module": {
                        "type": "string",
                        "description": (
                            "The module name to look up, e.g. 'auth', 'payment', "
                            "'profile', or 'notification'."
                        ),
                    }
                },
                "required": ["module"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_requirement_clarity",
            "description": (
                "Analyse whether a software requirement is clear enough to act on. "
                "Returns a clarity score (1-10), missing elements, and a suggestion."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "requirement": {
                        "type": "string",
                        "description": "The raw requirement text to analyse.",
                    }
                },
                "required": ["requirement"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Helper: execute a single tool call and return its result as a string
# ---------------------------------------------------------------------------

def _execute_tool(tool_call) -> str:
    """
    Dispatch a tool call to the correct function in TOOL_REGISTRY.

    Args:
        tool_call: A tool_call object from response.choices[0].message.tool_calls.

    Returns:
        The tool's return value serialised as a JSON string so it can be
        stored in the conversation history.
    """
    tool_name = tool_call.function.name

    # The LLM sends arguments as a JSON string — parse it into a dict
    args = json.loads(tool_call.function.arguments)

    print(f"\n  [ACT] Tool called : {tool_name}")
    print(f"        Arguments    : {args}")

    # Look up and call the function; raise clearly if the name is unknown
    if tool_name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool requested by LLM: '{tool_name}'")

    result = TOOL_REGISTRY[tool_name](**args)

    # Serialise so the result fits neatly inside a "tool" role message
    result_str = json.dumps(result, indent=2)
    print(f"        Result       : {result_str[:200]}{'...' if len(result_str) > 200 else ''}")
    return result_str


# ---------------------------------------------------------------------------
# Helper: one LLM call — keeps the DECIDE step readable in run_agent
# ---------------------------------------------------------------------------

def _call_llm(history: list):
    """
    Send the current conversation history to the LLM and return its response.

    Args:
        history: The full message list from ConversationMemory.get_history().

    Returns:
        The message object from response.choices[0].message.
    """
    response = client.chat.completions.create(
        model=MODEL,
        messages=history,
        tools=TOOLS,
    )
    return response.choices[0].message


# ---------------------------------------------------------------------------
# Main agent function
# ---------------------------------------------------------------------------

def run_agent(requirement: str) -> str:
    """
    Run the Decision-Making Test Agent on a single software requirement.

    The agent follows the OBSERVE → DECIDE → ACT → RESPOND loop, retrying
    up to max_retries times if its output fails validation.

    Args:
        requirement: A plain-English software requirement to analyse.

    Returns:
        The agent's final validated response as a string, or a failure
        message if max retries are exhausted.
    """
    print("\n" + "=" * 60)
    print("DECISION-MAKING TEST AGENT — starting session")
    print("=" * 60)

    # Set up the three core components
    memory = ConversationMemory(SYSTEM_PROMPT)
    retry = RetryManager(max_retries=3)

    # ── OBSERVE ─────────────────────────────────────────────────────────────
    # Log what the agent has been given to work with
    print(f"\n[OBSERVE] Requirement received:")
    print(f"  \"{requirement}\"")
    memory.add_user_message(requirement)

    # ── OUTER RETRY LOOP ────────────────────────────────────────────────────
    while retry.has_attempts_remaining():
        attempt_number = retry.current_attempt + 1
        print(f"\n{'─' * 60}")
        print(f"[DECIDE] Attempt {attempt_number} of {retry.max_retries} — calling LLM...")

        # ── DECIDE ──────────────────────────────────────────────────────────
        message = _call_llm(memory.get_history())

        # ── ACT (inner tool-call loop) ───────────────────────────────────────
        # The LLM may request multiple rounds of tool calls before it is ready
        # to produce a final answer; loop until there are no more tool calls.
        while message.tool_calls:
            print(f"\n[ACT] LLM requested {len(message.tool_calls)} tool call(s):")

            # Record the assistant's tool-call decision in memory FIRST —
            # the OpenAI API requires this message to precede tool results
            memory.add_tool_call(message)

            # Execute every requested tool and store each result
            for tool_call in message.tool_calls:
                result_str = _execute_tool(tool_call)
                memory.add_tool_result(tool_call.id, result_str)

            # DECIDE again — give the LLM the tool results and ask it to continue
            print(f"\n[DECIDE] Sending tool results back to LLM...")
            message = _call_llm(memory.get_history())

        # ── RESPOND ─────────────────────────────────────────────────────────
        # At this point the LLM has produced a plain text response (no tools)
        final_text = message.content or ""
        print(f"\n[RESPOND] Agent output (attempt {attempt_number}):")
        print(f"  {final_text.strip()}")

        # Validate that the output contains all required sections
        is_valid, reason = validate_agent_output(final_text)
        print(f"\n[RESPOND] Validation result: {reason}")

        if is_valid:
            # Success — persist the good answer and return it
            memory.add_assistant_message(final_text)
            print("\n[RESPOND] Output accepted. Session complete.")
            return final_text

        # Output failed validation — add the response and feedback to memory
        # so the next attempt has context on what to improve
        print(f"\n[RESPOND] Output invalid — requesting regeneration...")
        memory.add_assistant_message(final_text)
        memory.add_user_message(
            f"Your response is missing required sections. {reason} "
            "Please regenerate and ensure your response explicitly includes "
            "all three sections: RISK AREAS, WHAT TO TEST FIRST, and "
            "PRIORITY RECOMMENDATION."
        )

        retry.increment()

    # All retries exhausted — report failure clearly
    failure_msg = (
        f"Agent could not produce a valid response after "
        f"{retry.max_retries} attempt(s). "
        "Consider refining the system prompt or increasing max_retries."
    )
    print(f"\n[RESPOND] {failure_msg}")
    return failure_msg


# ---------------------------------------------------------------------------
# Smoke-test — run this file directly to see the full agent loop in action
# Requires OPENAI_API_KEY to be set in a .env file in this directory
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # Example requirements — try swapping these to see different agent behaviour
    EXAMPLE_REQUIREMENTS = [
        # Well-formed requirement referencing a known module
        (
            "The user must be able to complete a payment within 30 seconds. "
            "The system should handle declined cards and show an appropriate "
            "error message. Edge cases include expired cards and zero-value transactions."
        ),
        # Vague requirement — the agent should flag low clarity
        "Login should work better.",
    ]

    # Run the agent on the first example
    requirement = EXAMPLE_REQUIREMENTS[0]
    result = run_agent(requirement)

    print("\n" + "=" * 60)
    print("FINAL AGENT RESPONSE")
    print("=" * 60)
    print(result)

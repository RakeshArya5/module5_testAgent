"""
guardrails.py — Safety rails for the Decision-Making Test Agent.

Two mechanisms work together here:
  1. RetryManager  — limits how many times the agent may loop before giving up.
  2. validate_agent_output — checks that the agent's final answer is complete
     before it is shown to the user.

These are intentionally simple so students can read and modify them easily.
"""


# ---------------------------------------------------------------------------
# 1. RetryManager
# ---------------------------------------------------------------------------

class RetryManager:
    """
    Tracks how many times the agent has attempted a task and enforces a cap.

    Usage pattern inside an agent loop:
        retry = RetryManager(max_retries=3)
        while retry.has_attempts_remaining():
            result = call_llm(...)
            if good_enough(result):
                break
            retry.increment()
        else:
            handle_failure()
    """

    def __init__(self, max_retries: int = 3):
        """
        Initialise the manager.

        Args:
            max_retries: Maximum number of attempts allowed before the agent
                         must stop and report a failure.
        """
        self.max_retries = max_retries
        self._attempts = 0  # internal counter — always starts at zero

    @property
    def current_attempt(self) -> int:
        """Return the number of attempts used so far (read-only)."""
        return self._attempts

    def has_attempts_remaining(self) -> bool:
        """
        Return True if the agent is allowed to try again.

        The agent should call this at the top of each loop iteration.
        """
        return self._attempts < self.max_retries

    def increment(self):
        """
        Record that one attempt has been consumed.

        Call this after each failed iteration so the counter advances.
        """
        self._attempts += 1

    def reset(self):
        """
        Reset the counter back to zero.

        Useful when the same RetryManager instance is reused across multiple
        independent tasks within a single agent session.
        """
        self._attempts = 0


# ---------------------------------------------------------------------------
# 2. validate_agent_output
# ---------------------------------------------------------------------------

# Phrases the agent output MUST contain for each required section.
# Using lists means we accept several natural phrasings of the same concept.
REQUIRED_SECTIONS = {
    "risk areas": ["risk area", "risk areas", "high risk", "risky", "defect-prone"],
    "what to test first": [
        "test first",
        "start with",
        "begin with",
        "priority test",
        "first test",
        "test priority",
    ],
    "priority recommendation": [
        "recommend",
        "recommendation",
        "suggest",
        "priority",
        "prioritise",
        "prioritize",
        "focus on",
    ],
}


def validate_agent_output(output: str) -> tuple:
    """
    Check that the agent's output covers all required answer sections.

    A valid test-strategy response must address:
      - Risk areas     : which parts of the system carry the most risk.
      - What to test first : the recommended starting point.
      - Priority recommendation : an explicit actionable priority statement.

    Args:
        output: The raw string produced by the agent (LLM response text).

    Returns:
        A (is_valid, reason) tuple where:
          - is_valid (bool): True only when every required section is present.
          - reason (str): A human-readable explanation of what passed or failed.
    """
    lowered = output.lower()
    missing_sections = []

    # Check each required section against its accepted keyword phrases
    for section_name, accepted_phrases in REQUIRED_SECTIONS.items():
        section_present = any(phrase in lowered for phrase in accepted_phrases)
        if not section_present:
            missing_sections.append(section_name)

    # All sections found — output is usable
    if not missing_sections:
        return (True, "Output is valid. All required sections are present.")

    # One or more sections missing — tell the caller exactly what is absent
    missing_readable = ", ".join(f"'{s}'" for s in missing_sections)
    reason = (
        f"Output is incomplete. Missing sections: {missing_readable}. "
        "The agent should regenerate with explicit coverage of these areas."
    )
    return (False, reason)


# ---------------------------------------------------------------------------
# Quick smoke-test — run this file directly to see both mechanisms in action
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("RetryManager demo")
    print("=" * 60)

    retry = RetryManager(max_retries=3)
    print(f"Max retries allowed : {retry.max_retries}")

    # Simulate an agent loop that always fails until retries are exhausted
    while retry.has_attempts_remaining():
        print(f"  Attempt {retry.current_attempt + 1} — simulating a failed call...")
        retry.increment()

    print(f"Retries exhausted after {retry.current_attempt} attempt(s).")

    # Show that reset() works
    retry.reset()
    print(f"After reset, current_attempt = {retry.current_attempt}")

    print("\n" + "=" * 60)
    print("validate_agent_output demo")
    print("=" * 60)

    sample_outputs = [
        # Complete output — all sections present
        (
            "Based on the defect history, the main risk areas are the payment "
            "and auth modules. I recommend you test first the payment flow, "
            "particularly refund handling. My priority recommendation is to "
            "focus on regression testing for card validation before release."
        ),
        # Missing 'what to test first' and 'priority recommendation'
        (
            "The system has several risk areas including the auth module, "
            "which has a high defect count."
        ),
        # Missing only 'risk areas'
        (
            "I suggest starting with the login flow. My recommendation is to "
            "prioritise smoke tests before exploring edge cases."
        ),
    ]

    for i, output in enumerate(sample_outputs, start=1):
        is_valid, reason = validate_agent_output(output)
        print(f"\nSample {i}:")
        print(f"  Output preview : {output[:80]}...")
        print(f"  Is valid       : {is_valid}")
        print(f"  Reason         : {reason}")

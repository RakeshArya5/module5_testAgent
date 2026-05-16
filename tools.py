"""
tools.py — Tool functions available to the Decision-Making Test Agent.

Each function simulates a real QA tool call (defect lookup, requirement
analysis). In a production agent these would call real APIs or databases;
here we use mock data so students can run everything locally.
"""

# ---------------------------------------------------------------------------
# Tool 1: get_past_defects
# ---------------------------------------------------------------------------

# Mock defect database — keyed by module name.
# Each entry reflects what a real defect-tracking system might return.
DEFECT_DATABASE = {
    "auth": {
        "module": "auth",
        "defect_count": 27,
        "common_failure_areas": [
            "token expiry handling",
            "password reset flow",
            "OAuth callback errors",
            "session timeout edge cases",
        ],
        "last_failure_date": "2024-03-12",
    },
    "payment": {
        "module": "payment",
        "defect_count": 41,
        "common_failure_areas": [
            "currency conversion rounding",
            "duplicate transaction prevention",
            "card validation on retry",
            "refund state machine transitions",
        ],
        "last_failure_date": "2024-04-01",
    },
    "profile": {
        "module": "profile",
        "defect_count": 14,
        "common_failure_areas": [
            "avatar upload size limits",
            "unicode display name handling",
            "preference sync across devices",
        ],
        "last_failure_date": "2024-02-20",
    },
    "notification": {
        "module": "notification",
        "defect_count": 19,
        "common_failure_areas": [
            "push notification delivery delay",
            "email template rendering",
            "unsubscribe link expiry",
            "duplicate alerts on reconnect",
        ],
        "last_failure_date": "2024-03-28",
    },
}


def get_past_defects(module: str) -> dict:
    """
    Look up historical defect data for a given software module.

    Args:
        module: The name of the module to look up (e.g. "auth", "payment").

    Returns:
        A dict with keys: module, defect_count, common_failure_areas,
        last_failure_date — or a 'no data' response if the module is unknown.
    """
    # Normalise input so "Auth" and "AUTH" both match the key "auth"
    normalised = module.strip().lower()

    # Return real data if the module exists in our mock database
    if normalised in DEFECT_DATABASE:
        return DEFECT_DATABASE[normalised]

    # Graceful fallback — tell the agent there is simply no history yet
    return {
        "module": module,
        "defect_count": 0,
        "common_failure_areas": [],
        "last_failure_date": None,
        "note": (
            f"No defect history found for module '{module}'. "
            "This may be a new module or an unrecognised name."
        ),
    }


# ---------------------------------------------------------------------------
# Tool 2: check_requirement_clarity
# ---------------------------------------------------------------------------

# Keywords that signal a requirement has addressed each quality dimension.
# The agent uses the clarity score to decide whether to act or ask for more info.
CLARITY_SIGNALS = {
    "who": ["user", "admin", "customer", "tester", "system", "role", "actor"],
    "what": ["should", "must", "shall", "will", "needs to", "is required to"],
    "when": ["when", "after", "before", "within", "on", "once", "immediately"],
    "error_handling": ["error", "failure", "exception", "invalid", "reject", "fallback"],
    "edge_cases": ["edge", "boundary", "limit", "maximum", "minimum", "empty", "null"],
}


def check_requirement_clarity(requirement: str) -> dict:
    """
    Analyse whether a requirement is clear enough for a tester to act on.

    The function checks for five quality dimensions: who is involved, what
    must happen, when it happens, error handling, and edge cases. Each
    present dimension contributes 2 points to a 1-10 clarity score.

    Args:
        requirement: The raw requirement text to analyse.

    Returns:
        A dict with keys:
          - is_clear (bool): True when clarity_score >= 6.
          - missing_elements (list[str]): Dimensions that are absent.
          - clarity_score (int): Score from 1 to 10.
          - suggestion (str): Human-readable advice for the author.
    """
    lowered = requirement.lower()
    missing_elements = []

    # Check each dimension by scanning for any of its signal keywords
    for dimension, keywords in CLARITY_SIGNALS.items():
        dimension_found = any(kw in lowered for kw in keywords)
        if not dimension_found:
            missing_elements.append(dimension)

    # Score: 2 points per present dimension (5 dimensions × 2 = 10 max)
    present_count = len(CLARITY_SIGNALS) - len(missing_elements)
    clarity_score = max(1, present_count * 2)  # floor at 1 — never give a 0

    # A score of 6+ means at least 3 of 5 dimensions are covered
    is_clear = clarity_score >= 6

    # Build a plain-English suggestion based on what is missing
    if not missing_elements:
        suggestion = "Requirement looks well-formed. Safe to proceed."
    else:
        readable = ", ".join(m.replace("_", " ") for m in missing_elements)
        suggestion = (
            f"Consider adding detail about: {readable}. "
            "Clear requirements reduce ambiguity and rework."
        )

    return {
        "is_clear": is_clear,
        "missing_elements": missing_elements,
        "clarity_score": clarity_score,
        "suggestion": suggestion,
    }


# ---------------------------------------------------------------------------
# Tool registry — maps string names to callables.
# The agent looks up tool names here at runtime.
# ---------------------------------------------------------------------------

TOOL_REGISTRY = {
    "get_past_defects": get_past_defects,
    "check_requirement_clarity": check_requirement_clarity,
}


# ---------------------------------------------------------------------------
# Quick smoke-test — run this file directly to see both tools in action
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("TOOL 1: get_past_defects")
    print("=" * 60)

    for test_module in ["auth", "payment", "profile", "notification", "unknown_module"]:
        result = get_past_defects(test_module)
        print(f"\nModule: {test_module}")
        print(f"  Defect count      : {result['defect_count']}")
        print(f"  Failure areas     : {result.get('common_failure_areas', [])}")
        print(f"  Last failure date : {result.get('last_failure_date')}")
        if "note" in result:
            print(f"  Note              : {result['note']}")

    print("\n" + "=" * 60)
    print("TOOL 2: check_requirement_clarity")
    print("=" * 60)

    sample_requirements = [
        # Well-formed requirement
        "The user must be able to reset their password within 5 minutes. "
        "The system should handle invalid tokens and return an error message.",
        # Vague requirement — missing several dimensions
        "Login should work better.",
        # Partial requirement — missing error handling and edge cases
        "When the admin submits the form, the system should save the data.",
    ]

    for req in sample_requirements:
        result = check_requirement_clarity(req)
        print(f"\nRequirement: {req[:70]}{'...' if len(req) > 70 else ''}")
        print(f"  Is clear        : {result['is_clear']}")
        print(f"  Clarity score   : {result['clarity_score']} / 10")
        print(f"  Missing elements: {result['missing_elements']}")
        print(f"  Suggestion      : {result['suggestion']}")

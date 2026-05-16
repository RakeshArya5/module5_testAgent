"""
main.py — Entry point for the Decision-Making Test Agent.

Run this file from the terminal:
    python main.py

The student enters a software requirement at the prompt and the agent
analyses it, calls tools, validates its own output, and prints the result.
"""

from agent import run_agent

# Width of the separator lines used throughout the UI
_WIDTH = 60


def _separator(char: str = "=") -> str:
    """Return a full-width line of the given character."""
    return char * _WIDTH


def _get_requirement() -> str:
    """
    Prompt the student for a requirement and keep asking until they enter one.

    Returns:
        A non-empty requirement string (stripped of leading/trailing whitespace).
    """
    while True:
        requirement = input("\nEnter a software requirement:\n> ").strip()

        # Reject blank input so the agent always has something to work with
        if requirement:
            return requirement

        print("  Requirement cannot be empty. Please try again.")


def main():
    """
    Main interaction loop — runs until the student chooses to exit.

    Each iteration:
      1. Asks the student for a requirement
      2. Runs the agent (which prints its internal OBSERVE/DECIDE/ACT/RESPOND loop)
      3. Displays the final validated result in a clean format
      4. Asks whether to continue or exit
    """
    # ── Welcome header ───────────────────────────────────────────────────────
    print(_separator())
    print("  DECISION-MAKING TEST AGENT")
    print("  Module 5 — GenAI & LLM Engineering for Testers")
    print(_separator())
    print(
        "\nThis agent analyses software requirements and produces a "
        "structured test strategy using past defect data and requirement "
        "clarity checks."
    )
    print("\nType a requirement below and press Enter to begin.")

    # ── Interaction loop ─────────────────────────────────────────────────────
    while True:
        requirement = _get_requirement()

        # run_agent() handles the full OBSERVE/DECIDE/ACT/RESPOND loop and
        # prints progress as it runs; it returns the final validated answer.
        result = run_agent(requirement)

        # Display the final answer in a clean block separate from the loop output
        print("\n" + _separator())
        print("  FINAL RESULT")
        print(_separator())
        print(result.strip())
        print(_separator())

        # ── Continue or exit ─────────────────────────────────────────────────
        again = input("\nWould you like to test another requirement? (y/n): ").strip().lower()
        if again != "y":
            break

    # ── Closing message ──────────────────────────────────────────────────────
    print("\n" + _separator())
    print("  Thanks for using the Decision-Making Test Agent.")
    print("  Happy testing!")
    print(_separator() + "\n")


if __name__ == "__main__":
    main()

"""
memory.py — Conversation history manager for the Decision-Making Test Agent.

ConversationMemory stores every message in the format the OpenAI Chat
Completions API expects, so the full context is always ready to send.

Message roles used:
  "system"    — the agent's instructions (set once at init)
  "user"      — input from the human or a retry prompt
  "assistant" — a plain text reply from the LLM
  "tool"      — the result returned after executing a tool
"""


class ConversationMemory:
    """
    Maintains an ordered list of messages for a single agent session.

    Each item in self.history is a plain dict that the OpenAI API accepts
    directly as an element of the 'messages' parameter.
    """

    def __init__(self, system_prompt: str):
        """
        Initialise memory with the agent's system prompt as the first message.

        Args:
            system_prompt: Instructions that tell the LLM how to behave.
                           This is always kept as the first history entry.
        """
        # Store the system prompt so we can restore it on clear()
        self._system_prompt = system_prompt

        # The history list is what we send to the API on every LLM call
        self.history = [{"role": "system", "content": system_prompt}]

    # ------------------------------------------------------------------
    # Methods for adding each type of message
    # ------------------------------------------------------------------

    def add_user_message(self, content: str):
        """
        Append a user-role message (human input or retry feedback).

        Args:
            content: The text the user — or the retry loop — is sending.
        """
        self.history.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str):
        """
        Append a plain assistant reply (no tool calls involved).

        Args:
            content: The LLM's final text response.
        """
        self.history.append({"role": "assistant", "content": content})

    def add_tool_call(self, message):
        """
        Append the assistant message that contains one or more tool calls.

        The OpenAI API requires that, before any tool result, the history
        includes the exact assistant message that requested the tool call
        (with its tool_calls list). This method converts the raw SDK
        message object into the plain dict format the API expects.

        Args:
            message: The message object from response.choices[0].message
                     when tool_calls is not None.
        """
        # Build the dict manually so students can see the exact structure
        self.history.append({
            "role": "assistant",
            "content": message.content,   # usually None when tools are used
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": tc.type,       # always "function"
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,  # JSON string
                    },
                }
                for tc in message.tool_calls
            ],
        })

    def add_tool_result(self, tool_call_id: str, content: str):
        """
        Append the result of a tool execution back into the conversation.

        The tool_call_id links this result to the specific tool call that
        triggered it — required by the OpenAI API.

        Args:
            tool_call_id: The id from the tool_call object (e.g. "call_abc").
            content: The tool's return value, serialised as a string.
        """
        self.history.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        })

    # ------------------------------------------------------------------
    # Read and reset
    # ------------------------------------------------------------------

    def get_history(self) -> list:
        """
        Return the full conversation history ready to pass to the OpenAI API.

        Returns:
            A list of message dicts ordered oldest-first.
        """
        return self.history

    def clear(self):
        """
        Reset history back to just the system prompt.

        Useful between independent agent tasks in the same session.
        """
        self.history = [{"role": "system", "content": self._system_prompt}]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def message_count(self) -> int:
        """
        Number of messages in history, excluding the system prompt.

        Returns:
            int: 0 when only the system prompt exists.
        """
        # Subtract 1 to exclude the system prompt at index 0
        return len(self.history) - 1


# ---------------------------------------------------------------------------
# Smoke-test — run this file directly to see ConversationMemory in action
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("ConversationMemory demo (no API calls needed)")
    print("=" * 60)

    # --- Initialise ---------------------------------------------------------
    memory = ConversationMemory(system_prompt="You are a helpful test agent.")
    print(f"\nAfter init — message_count  : {memory.message_count}")
    print(f"History entries             : {len(memory.get_history())}")

    # --- Add a user message -------------------------------------------------
    memory.add_user_message("Check the auth module for defects.")
    print(f"\nAfter user message — message_count : {memory.message_count}")

    # --- Simulate a tool call from the assistant ----------------------------
    # In real usage this object comes from response.choices[0].message.
    # We use a simple namespace here so students don't need an API key to run
    # this demo.
    class _FakeFunctionCall:
        name = "get_past_defects"
        arguments = '{"module": "auth"}'

    class _FakeToolCall:
        id = "call_demo_001"
        type = "function"
        function = _FakeFunctionCall()

    class _FakeAssistantMessage:
        content = None
        tool_calls = [_FakeToolCall()]

    memory.add_tool_call(_FakeAssistantMessage())
    print(f"\nAfter tool_call message — message_count : {memory.message_count}")

    # --- Add the tool result ------------------------------------------------
    memory.add_tool_result(
        tool_call_id="call_demo_001",
        content="{'module': 'auth', 'defect_count': 27, ...}",
    )
    print(f"After tool result  — message_count : {memory.message_count}")

    # --- Add a plain assistant reply ----------------------------------------
    memory.add_assistant_message("RISK AREAS: token expiry ...")
    print(f"After assistant msg — message_count : {memory.message_count}")

    # --- Inspect full history -----------------------------------------------
    print("\nFull history:")
    for i, msg in enumerate(memory.get_history()):
        role = msg["role"]
        preview = str(msg.get("content") or msg.get("tool_calls", ""))[:60]
        print(f"  [{i}] role={role:<10} | {preview}")

    # --- Clear and confirm --------------------------------------------------
    memory.clear()
    print(f"\nAfter clear — message_count : {memory.message_count}")
    print(f"             history length : {len(memory.get_history())}")
    print("(Only the system prompt remains — history is reset.)")

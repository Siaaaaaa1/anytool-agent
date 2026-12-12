APPWORLD_THINK_DIRECTIVE = (
    "\n\n## Reasoning requirement (per-step intention)\n"
    "Before EACH Python code block, write a first-person intention inside "
    "<thinking>...</thinking>. State what this step does and why, and where each key "
    "argument comes from (user-provided / a value quoted from a specific previous API "
    "response / computed — show the logic).\n"
    "Rules:\n"
    "- The API you mention in thinking MUST match the API in the code block. Do NOT explore "
    "alternative paths in thinking — commit to the action you will take.\n"
    "- After </thinking>, give the ```python code block."
)


def with_action_directive(content: str, directive: str = APPWORLD_THINK_DIRECTIVE) -> str:
    """Use the same system instruction for expert actions, SFT and policy rollouts."""
    content = content.strip()
    if "Reasoning requirement" in content or directive.strip() in content:
        return content
    return content + "\n" + directive.strip()


def rollout_messages(state: list[dict], query: str | None) -> list[dict]:
    """Keep the official instruction unless a synthetic task supplies its own."""
    messages = [dict(message) for message in state]
    if [m.get("role") for m in messages] != ["system", "user"]:
        raise ValueError("Expected an AppWorld system prompt and user instruction")
    messages[0]["content"] = with_action_directive(messages[0]["content"])
    if query:
        messages[1]["content"] = query
    return messages

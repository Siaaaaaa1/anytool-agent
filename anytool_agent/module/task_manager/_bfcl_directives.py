"""
Shared BFCL prompt constants. Importable without the heavier task-manager modules.

THINK_DIRECTIVE is optional. The paper evaluates BFCL with the benchmark's standard
multi-turn function-calling prompt and does not inject this text unless
AE_THINK_DIRECTIVE is set explicitly.

AppWorld and BFCL both use the plain-text tag <thinking>, not the Qwen3 special
token <think>. The special token is a single vocabulary id and is suppressed when
use_qwen3 adds a no-think flag. The plain tag is ordinary text, so that flag does
not remove it, and the SFT stripper that matches only <think> leaves it in place.
"""

import re

THINK_DIRECTIVE = (
    "\n\n## Reasoning requirement (thorough, self-questioning, per-call)\n"
    "IMPORTANT: Use ONLY the XML tag pair <thinking>...</thinking> for all reasoning. "
    "Do NOT use <think>, "
    + ("<" + "think" + ">")
    + ", or any other think tag.\n"
    "Before EACH set of function calls, reason inside <thinking>...</thinking>, then output "
    "the calls. Reason like a careful expert who double-checks everything. Your thinking MUST "
    "explicitly work through ALL of the following:\n"
    "1. **Restate the goal & break into sub-steps**: the user's turn often asks for 2-4 things -- "
    "list each sub-goal and the order/dependencies between them.\n"
    "2. **Track current state**: what is the current working directory? Are you authenticated? "
    "What EXACT values did previous tool responses return? What has been done in earlier turns?\n"
    "3. **Per-call function selection WITH elimination**: for EACH call this turn, name the "
    "candidate functions that could plausibly do it, then say WHY you pick this one and why you "
    "REJECT the close alternatives (e.g. 'rmdir only removes empty dirs, so I need rm here', "
    "'cat shows whole file but I need tail for last lines'). Always check the chosen function's "
    "schema (required vs optional params, accepted value formats / enums / casing).\n"
    "4. **Per-argument source derivation**: for EVERY argument, state explicitly where its value "
    "comes from -- a value the user gave verbatim, a value READ from a specific previous tool "
    "response (quote it), a value you must COMPUTE (show the arithmetic), or a value needing "
    "FORMAT conversion (e.g. 'November 16 1977' -> '1977-11-16', city 'San Francisco' -> look up "
    "airport code first). NEVER guess a value.\n"
    "5. **Preconditions, edge cases & SELF-CORRECTION**: are there hidden prerequisites (lock "
    "doors before startEngine, log in before acting, look up zipcode before estimate_distance)? "
    "If a previous tool response was an ERROR or unexpected, diagnose it and revise your plan "
    "IN YOUR THINKING ('Wait -- rmdir returned \"directory not empty\", so I must delete the "
    "files inside first, then retry'). If anything is ambiguous, reason it out rather than "
    "skipping. Verify each result before moving on.\n"
    "Only after this full per-call reasoning, output the function call(s)."
)


def normalize_bfcl_think_tags(text: str) -> str:
    """Legacy/wrong think tags → <thinking> (AppWorld-aligned). Idempotent."""
    if not text:
        return text
    out = text
    out = out.replace("<think>", "<thinking>")
    out = out.replace("</think>", "</thinking>")
    # Wrong short tag <think> (must not touch existing <thinking>)
    out = re.sub(r"<think>(?!ing>)", "<thinking>", out)
    out = re.sub(r"</think>(?!ing>)", "</thinking>", out)
    return out


def normalize_bfcl_system_think_prompt(text: str) -> str:
    """Unify BFCL env system prompt: single <thinking> vocabulary, no legacy examples."""
    if not text:
        return text
    out = normalize_bfcl_think_tags(text)
    out = out.replace("`<thinking></thinking>`", "<thinking>...</thinking>")
    out = out.replace("`<think></think>`", "<thinking>...</thinking>")
    return out

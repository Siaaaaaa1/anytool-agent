"""Unit tests for prompt_critical_diff.py — LLM response parsing."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from anytool_agent.module.task_manager.strategies.api_driven.utils.prompt_critical_diff import (
    get_critical_diff_prompt,
    parse_critical_diff_response,
)


def test_prompt_generation():
    system, user = get_critical_diff_prompt(
        user_query="Send $25 to Bob",
        db_diff={
            "db_changes": {
                "venmo.PaymentRequest": {
                    "added": [{"receiver_id": 42, "amount": 25.0}],
                    "updated": [],
                    "removed": [],
                }
            }
        },
    )
    assert "AppWorld Task Evaluator" in system
    assert "Send $25 to Bob" in user
    assert "venmo.PaymentRequest" in user
    print("  [PASS] test_prompt_generation")


def test_prompt_with_trajectory():
    system, user = get_critical_diff_prompt(
        user_query="test query",
        db_diff={"db_changes": {}},
        trajectory_summary="Step 1: login\nStep 2: send payment",
    )
    assert "Strong-model API call summary" in user
    assert "Step 1: login" in user
    print("  [PASS] test_prompt_with_trajectory")


def test_prompt_truncation():
    big_diff = {"db_changes": {"x": "y" * 40000}}
    system, user = get_critical_diff_prompt(
        user_query="test",
        db_diff=big_diff,
    )
    assert "truncated" in user
    print("  [PASS] test_prompt_truncation")


def test_parse_valid_fenced():
    response = '''Here is my analysis:

```json
{
  "critical_changes": {
    "venmo.PaymentRequest": {
      "change_type": "added",
      "count": 1,
      "match_fields": ["receiver_id", "amount"],
      "match_values": [{"receiver_id": 42, "amount": 25.0}]
    }
  },
  "side_effects": ["venmo.Notification"],
  "answer": null,
  "task_must_complete": true,
  "reasoning": "User asked to send payment request."
}
```'''
    result = parse_critical_diff_response(response)
    assert result is not None
    assert "venmo.PaymentRequest" in result["critical_changes"]
    assert result["critical_changes"]["venmo.PaymentRequest"]["count"] == 1
    assert result["side_effects"] == ["venmo.Notification"]
    assert result["answer"] is None
    assert result["task_must_complete"] is True
    print("  [PASS] test_parse_valid_fenced")


def test_parse_no_fence():
    response = '''{
  "critical_changes": {
    "todoist.Task": {
      "change_type": "removed",
      "count": 2,
      "match_fields": ["title"],
      "match_values": [{"title": "A"}, {"title": "B"}]
    }
  },
  "side_effects": [],
  "answer": null,
  "task_must_complete": true,
  "reasoning": "Delete tasks"
}'''
    result = parse_critical_diff_response(response)
    assert result is not None
    assert result["critical_changes"]["todoist.Task"]["count"] == 2
    print("  [PASS] test_parse_no_fence")


def test_parse_with_answer():
    response = '''```json
{
  "critical_changes": {},
  "side_effects": [],
  "answer": 42,
  "task_must_complete": true,
  "reasoning": "QA task"
}
```'''
    result = parse_critical_diff_response(response)
    assert result is not None
    assert result["answer"] == 42
    print("  [PASS] test_parse_with_answer")


def test_parse_invalid():
    assert parse_critical_diff_response("") is None
    assert parse_critical_diff_response("not json at all") is None
    assert parse_critical_diff_response('{"no_critical_changes": {}}') is None
    assert parse_critical_diff_response('{"critical_changes": "not a dict"}') is None
    print("  [PASS] test_parse_invalid")


def test_parse_defaults():
    response = '{"critical_changes": {"a.B": {"change_type": "added"}}}'
    result = parse_critical_diff_response(response)
    assert result is not None
    assert result["side_effects"] == []
    assert result["answer"] is None
    assert result["task_must_complete"] is True
    spec = result["critical_changes"]["a.B"]
    assert spec["match_fields"] == []
    assert spec["match_values"] == []
    assert spec["count"] == 0
    print("  [PASS] test_parse_defaults")


def test_parse_bad_spec():
    response = '{"critical_changes": {"a.B": "not a dict", "c.D": {"change_type": "added"}}}'
    result = parse_critical_diff_response(response)
    assert result is not None
    assert "a.B" not in result["critical_changes"]
    assert "c.D" in result["critical_changes"]
    print("  [PASS] test_parse_bad_spec")


if __name__ == "__main__":
    print("=== prompt_critical_diff unit tests ===")
    test_prompt_generation()
    test_prompt_with_trajectory()
    test_prompt_truncation()
    test_parse_valid_fenced()
    test_parse_no_fence()
    test_parse_with_answer()
    test_parse_invalid()
    test_parse_defaults()
    test_parse_bad_spec()
    print("\n All prompt_critical_diff tests passed!")

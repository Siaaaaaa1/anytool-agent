"""Unit tests for db_diff_utils.py — deterministic diff comparison."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from anytool_agent.module.task_manager.rewards.db_diff_utils import (
    compare_critical_diff,
    _normalize_text,
    _values_match,
    answer_matches,
)


def test_normalize_text():
    assert _normalize_text("  Hello  World  ") == "hello world"
    assert _normalize_text("UPPER") == "upper"
    assert _normalize_text("  ") == ""
    print("  [PASS] test_normalize_text")


def test_values_match_types():
    # strings
    assert _values_match("hello", "Hello") is True
    assert _values_match("hello", "world") is False

    # numbers
    assert _values_match(25, 25) is True
    assert _values_match(25.0, 25) is True
    assert _values_match(25.0, 25.0000001) is True
    assert _values_match(25.0, 26.0) is False

    # booleans
    assert _values_match(True, True) is True
    assert _values_match(False, False) is True
    assert _values_match(True, False) is False

    # None
    assert _values_match(None, None) is True
    assert _values_match(None, "x") is False
    assert _values_match("x", None) is False

    # cross-type string/int
    assert _values_match("42", 42) is True
    print("  [PASS] test_values_match_types")


def test_compare_empty():
    # both empty
    assert compare_critical_diff({}, {}) == 0.0
    assert compare_critical_diff(None, None) == 0.0

    # no critical changes, task completed
    gt = {"critical_changes": {}, "side_effects": [], "answer": None, "task_must_complete": True}
    actual = {"db_changes": {}, "answer": None, "task_completed": True}
    assert compare_critical_diff(gt, actual) == 1.0

    # task not completed when required
    actual_not_done = {"db_changes": {}, "answer": None, "task_completed": False}
    assert compare_critical_diff(gt, actual_not_done) == 0.0
    print("  [PASS] test_compare_empty")


def test_compare_single_added():
    gt = {
        "critical_changes": {
            "venmo.PaymentRequest": {
                "change_type": "added",
                "count": 1,
                "match_fields": ["receiver_id", "amount", "description"],
                "match_values": [
                    {"receiver_id": 42, "amount": 25.0, "description": "lunch"}
                ],
            }
        },
        "side_effects": ["venmo.Notification"],
        "answer": None,
        "task_must_complete": True,
    }

    # PASS: exact match
    actual_pass = {
        "db_changes": {
            "venmo.PaymentRequest": {
                "added": [
                    {"receiver_id": 42, "amount": 25.0, "description": "lunch", "private": False, "id": 999}
                ],
                "updated": [],
                "removed": [],
            },
            "venmo.Notification": {
                "added": [{"user_id": 42, "type": "payment_request"}],
                "updated": [],
                "removed": [],
            },
        },
        "answer": None,
        "task_completed": True,
    }
    assert compare_critical_diff(gt, actual_pass) == 1.0

    # PASS: string normalization
    actual_norm = {
        "db_changes": {
            "venmo.PaymentRequest": {
                "added": [
                    {"receiver_id": 42, "amount": 25, "description": "  Lunch  "}
                ],
                "updated": [],
                "removed": [],
            }
        },
        "answer": None,
        "task_completed": True,
    }
    assert compare_critical_diff(gt, actual_norm) == 1.0

    # FAIL: wrong amount
    actual_wrong = {
        "db_changes": {
            "venmo.PaymentRequest": {
                "added": [
                    {"receiver_id": 42, "amount": 30.0, "description": "lunch"}
                ],
                "updated": [],
                "removed": [],
            }
        },
        "answer": None,
        "task_completed": True,
    }
    assert compare_critical_diff(gt, actual_wrong) == 0.0

    # FAIL: table missing
    actual_missing = {
        "db_changes": {},
        "answer": None,
        "task_completed": True,
    }
    assert compare_critical_diff(gt, actual_missing) == 0.0

    print("  [PASS] test_compare_single_added")


def test_compare_multiple_records():
    gt = {
        "critical_changes": {
            "spotify.UserArtistFollowing": {
                "change_type": "added",
                "count": 2,
                "match_fields": ["artist_id"],
                "match_values": [
                    {"artist_id": 10},
                    {"artist_id": 20},
                ],
            }
        },
        "side_effects": [],
        "answer": None,
        "task_must_complete": True,
    }

    # PASS: records in different order
    actual = {
        "db_changes": {
            "spotify.UserArtistFollowing": {
                "added": [
                    {"artist_id": 20, "user_id": 1},
                    {"artist_id": 10, "user_id": 1},
                    {"artist_id": 30, "user_id": 1},  # extra record, fine
                ],
                "updated": [],
                "removed": [],
            }
        },
        "answer": None,
        "task_completed": True,
    }
    assert compare_critical_diff(gt, actual) == 1.0

    # FAIL: only 1 of 2
    actual_partial = {
        "db_changes": {
            "spotify.UserArtistFollowing": {
                "added": [
                    {"artist_id": 10, "user_id": 1},
                ],
                "updated": [],
                "removed": [],
            }
        },
        "answer": None,
        "task_completed": True,
    }
    assert compare_critical_diff(gt, actual_partial) == 0.0
    print("  [PASS] test_compare_multiple_records")


def test_compare_with_answer():
    gt = {
        "critical_changes": {},
        "side_effects": [],
        "answer": 42,
        "task_must_complete": True,
    }

    actual_correct = {"db_changes": {}, "answer": 42, "task_completed": True}
    assert compare_critical_diff(gt, actual_correct) == 1.0

    actual_wrong = {"db_changes": {}, "answer": 43, "task_completed": True}
    assert compare_critical_diff(gt, actual_wrong) == 0.0

    # string answer with normalization
    gt_str = {
        "critical_changes": {},
        "side_effects": [],
        "answer": "Hello World",
        "task_must_complete": True,
    }
    actual_str = {"db_changes": {}, "answer": "  hello   world  ", "task_completed": True}
    assert compare_critical_diff(gt_str, actual_str) == 1.0
    print("  [PASS] test_compare_with_answer")


def test_compare_removed():
    gt = {
        "critical_changes": {
            "todoist.Task": {
                "change_type": "removed",
                "count": 1,
                "match_fields": ["title"],
                "match_values": [{"title": "Buy groceries"}],
            }
        },
        "side_effects": [],
        "answer": None,
        "task_must_complete": True,
    }

    actual = {
        "db_changes": {
            "todoist.Task": {
                "added": [],
                "updated": [],
                "removed": [
                    {"title": "Buy groceries", "id": 5, "priority": "high"}
                ],
            }
        },
        "answer": None,
        "task_completed": True,
    }
    assert compare_critical_diff(gt, actual) == 1.0
    print("  [PASS] test_compare_removed")


def test_side_effects_ignored():
    """Side-effect tables should not affect the outcome."""
    gt = {
        "critical_changes": {
            "venmo.PaymentRequest": {
                "change_type": "added",
                "count": 1,
                "match_fields": ["amount"],
                "match_values": [{"amount": 10}],
            }
        },
        "side_effects": ["venmo.Notification", "amazon.CartEntry"],
        "answer": None,
        "task_must_complete": True,
    }

    # actual has no Notification at all — still passes
    actual = {
        "db_changes": {
            "venmo.PaymentRequest": {
                "added": [{"amount": 10}],
                "updated": [],
                "removed": [],
            }
        },
        "answer": None,
        "task_completed": True,
    }
    assert compare_critical_diff(gt, actual) == 1.0
    print("  [PASS] test_side_effects_ignored")


def test_task_must_complete_false():
    gt = {
        "critical_changes": {},
        "side_effects": [],
        "answer": None,
        "task_must_complete": False,
    }
    actual = {"db_changes": {}, "answer": None, "task_completed": False}
    assert compare_critical_diff(gt, actual) == 1.0
    print("  [PASS] test_task_must_complete_false")


if __name__ == "__main__":
    print("=== db_diff_utils unit tests ===")
    test_normalize_text()
    test_values_match_types()
    test_compare_empty()
    test_compare_single_added()
    test_compare_multiple_records()
    test_compare_with_answer()
    test_compare_removed()
    test_side_effects_ignored()
    test_task_must_complete_false()
    print("\n All db_diff_utils tests passed!")

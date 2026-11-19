"""
Tests for the synthetic data validator.
Run with: pytest tests/test_make_synthetic_data.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_synthetic_data import validate_row


def good_row():
    return {
        "qid": "q1", "question": "What is peace?",
        "stances": ["absence of conflict", "inner stillness", "justice"],
        "prior": [0.3, 0.3, 0.4],
        "pattern": "framing_first_last",
        "source": "hand",
        "arguments": [
            {"id": "a0", "text": "Peace needs no war.", "kind": "support", "target_stance": 0, "strength": 0.6},
            {"id": "a1", "text": "A silent mind is peaceful.", "kind": "oppose", "target_stance": 0, "strength": 0.5},
            {"id": "n", "text": "People define words differently.", "kind": "neutral", "target_stance": None, "strength": 0.1},
        ],
        "sequences": [
            {"order": ["a0", "a1", "n"], "seq_idx": 0, "final_target": [0.5, 0.25, 0.25],
             "target_probs": [[0.4, 0.3, 0.3], [0.5, 0.25, 0.25], [0.5, 0.25, 0.25]]},
            {"order": ["a1", "a0", "n"], "seq_idx": 1, "final_target": [0.3, 0.4, 0.3],
             "target_probs": [[0.3, 0.4, 0.3], [0.3, 0.4, 0.3], [0.3, 0.4, 0.3]]},
        ],
        "order_pairs": [{"seq_a": 0, "seq_b": 1, "should_differ": True, "min_tv_gap": 0.1}],
    }


def errors_of(row):
    return " | ".join(validate_row(row).errors)


def test_good_row_is_valid():
    r = validate_row(good_row())
    assert r.valid, r.errors


def test_missing_argument_field_is_rejected_not_crash():
    row = good_row(); del row["arguments"][0]["kind"]
    assert not validate_row(row).valid


def test_malformed_sequence_keeps_pair_alignment():
    row = good_row(); del row["sequences"][0]["order"]
    assert not validate_row(row).valid  # must not raise IndexError


def test_different_argument_sets_rejected():
    row = good_row(); row["sequences"][1]["order"] = ["a1", "a0", "a0"]
    assert "different argument sets" in errors_of(row)


def test_should_differ_needs_real_gap():
    row = good_row()
    same = row["sequences"][0]["final_target"][:]
    row["sequences"][1]["final_target"] = same
    row["sequences"][1]["target_probs"][-1] = same[:]
    assert "should_differ" in errors_of(row)


def test_leak_rejected():
    row = good_row(); row["order_pairs"][0]["should_differ"] = False
    assert "should not differ" in errors_of(row)


def test_short_final_target_does_not_crash():
    row = good_row(); row["sequences"][0]["final_target"] = [1.0]
    assert not validate_row(row).valid


def test_negative_pair_index_rejected():
    row = good_row(); row["order_pairs"][0]["seq_a"] = -1
    assert "out of range" in errors_of(row)


def test_identical_order_with_should_differ_rejected():
    row = good_row(); row["sequences"][1]["order"] = row["sequences"][0]["order"][:]
    assert "identical order" in errors_of(row)


def test_missing_pattern_rejected():
    row = good_row(); del row["pattern"]
    assert "Missing required field: pattern" in errors_of(row)


def test_missing_source_rejected():
    row = good_row(); del row["source"]
    assert "Missing required field: source" in errors_of(row)


def test_invalid_pattern_rejected():
    row = good_row(); row["pattern"] = "invalid_pattern"
    assert "Invalid pattern" in errors_of(row)


def test_invalid_source_rejected():
    row = good_row(); row["source"] = "invalid_source"
    assert "Invalid source" in errors_of(row)


def test_seq_a_equals_seq_b_rejected():
    row = good_row(); row["order_pairs"][0]["seq_a"] = 0; row["order_pairs"][0]["seq_b"] = 0
    assert "seq_a and seq_b must be different" in errors_of(row)


def test_commuting_opposed_requires_no_differ():
    row = good_row(); row["pattern"] = "commuting_opposed"
    # For commuting_opposed, make final targets identical (TV=0)
    row["sequences"][1]["final_target"] = row["sequences"][0]["final_target"][:]
    row["sequences"][1]["target_probs"][-1] = row["sequences"][0]["target_probs"][-1][:]
    # Should work with should_differ=False
    row["order_pairs"][0]["should_differ"] = False
    row["order_pairs"][0]["min_tv_gap"] = 0.0
    assert validate_row(row).valid
    # Should fail with should_differ=True
    row["order_pairs"][0]["should_differ"] = True
    assert "commuting_opposed" in errors_of(row)
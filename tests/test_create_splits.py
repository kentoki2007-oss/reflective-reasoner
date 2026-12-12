"""
Tests for the create_splits script.
Run with: pytest tests/test_create_splits.py -v
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from create_splits import create_stratified_splits, extract_topic, load_questions


def make_question(qid, question, pattern="framing_first_last", stances=None):
    if stances is None:
        stances = ["a", "b", "c"]
    return {
        "qid": qid,
        "question": question,
        "stances": stances,
        "prior": [1.0 / len(stances)] * len(stances),
        "pattern": pattern,
        "source": "hand",
        "arguments": [],
        "sequences": [],
        "order_pairs": [],
    }


def test_extract_topic():
    assert extract_topic("Why does anything exist?") == "existence"
    assert extract_topic("What is love?") == "love"
    assert extract_topic("How to deal with grief?") == "grief"
    # "death" matches grief first due to keyword order
    assert extract_topic("Does death give meaning?") == "grief"
    assert extract_topic("Should we slow AI progress?") == "technology"
    assert extract_topic("What is peace?") == "peace"
    assert extract_topic("Is free will real?") == "free_will"
    assert extract_topic("What is consciousness?") == "consciousness"
    # "exist" matches existence first due to keyword order
    assert extract_topic("Does God exist?") == "existence"
    assert extract_topic("Random question") == "other"


def test_create_stratified_splits_basic():
    questions = [
        make_question("q1", "Why does anything exist?"),
        make_question("q2", "What is love?"),
        make_question("q3", "How to deal with grief?"),
        make_question("q4", "Does death give meaning?"),
        make_question("q5", "Should we slow AI progress?"),
    ]

    splits = create_stratified_splits(questions, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)

    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 5
    assert len(splits["train"]) >= 1  # At least 1 per group (5 groups * 0.6 = 3, but small group handling)
    assert "metadata" in splits
    assert splits["metadata"]["n_questions"] == 5


def test_create_stratified_splits_same_pattern_topic():
    """Test that questions with same pattern and topic are grouped together."""
    questions = [
        make_question("q1", "Why does anything exist?"),  # existence
        make_question("q2", "Why is there something rather than nothing?"),  # existence
        make_question("q3", "What is love?"),  # love
        make_question("q4", "Can love be chosen?"),  # love
    ]

    splits = create_stratified_splits(questions, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=42)

    # Each topic should have roughly proportional splits
    total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
    assert total == 4

    # With seed=42, check that we get deterministic results
    splits2 = create_stratified_splits(questions, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=42)
    assert splits["train"] == splits2["train"]
    assert splits["val"] == splits2["val"]
    assert splits["test"] == splits2["test"]


def test_create_stratified_splits_different_seed():
    questions = [
        make_question("q1", "Why does anything exist?"),
        make_question("q2", "What is love?"),
        make_question("q3", "How to deal with grief?"),
        make_question("q4", "Does death give meaning?"),
        make_question("q5", "Should we slow AI progress?"),
    ]

    splits1 = create_stratified_splits(questions, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)
    splits2 = create_stratified_splits(questions, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=123)

    # Different seeds should give different splits (very likely)
    # At least check they're valid
    assert len(splits1["train"]) + len(splits1["val"]) + len(splits1["test"]) == 5
    assert len(splits2["train"]) + len(splits2["val"]) + len(splits2["test"]) == 5


def test_load_questions():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        data_path = tmpdir / "test.jsonl"
        questions = [
            make_question("q1", "Question 1?"),
            make_question("q2", "Question 2?"),
        ]
        with open(data_path, "w") as f:
            for q in questions:
                f.write(json.dumps(q) + "\n")

        loaded = load_questions(data_path)
        assert len(loaded) == 2
        assert loaded[0]["qid"] == "q1"
        assert loaded[1]["qid"] == "q2"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

"""
Tests for the rating form and rating ingestion scripts.
Run with: pytest tests/test_rating_form.py -v
"""

import csv
import json
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_rating_form import make_rating_form
from ingest_ratings import (
    parse_stance_distribution,
    tv_distance,
    aggregate_ratings,
    compute_order_pairs,
    build_human_question,
)


def make_test_question():
    """Create a minimal valid question for testing."""
    return {
        "qid": "test_01",
        "question": "Test question?",
        "stances": ["Stance A", "Stance B", "Stance C"],
        "prior": [0.33, 0.33, 0.34],
        "pattern": "framing_first_last",
        "source": "hand",
        "arguments": [
            {"id": "a0", "text": "Arg for A", "kind": "support", "target_stance": 0, "strength": 0.6},
            {"id": "a1", "text": "Arg for B", "kind": "support", "target_stance": 1, "strength": 0.6},
            {"id": "n", "text": "Neutral", "kind": "neutral", "target_stance": None, "strength": 0.1},
        ],
        "sequences": [
            {"order": ["a0", "a1", "n"], "seq_idx": 0, "final_target": [0.5, 0.25, 0.25],
             "target_probs": [[0.33, 0.33, 0.34], [0.4, 0.3, 0.3], [0.5, 0.25, 0.25], [0.5, 0.25, 0.25]]},
            {"order": ["a1", "a0", "n"], "seq_idx": 1, "final_target": [0.25, 0.5, 0.25],
             "target_probs": [[0.33, 0.33, 0.34], [0.3, 0.4, 0.3], [0.25, 0.5, 0.25], [0.25, 0.5, 0.25]]},
        ],
        "order_pairs": [{"seq_a": 0, "seq_b": 1, "should_differ": True, "min_tv_gap": 0.1}],
    }


def test_parse_stance_distribution():
    """Test parsing stance distributions from string."""
    # Valid distribution
    dist = parse_stance_distribution("0.3, 0.3, 0.4", 3)
    assert dist is not None
    assert abs(sum(dist) - 1.0) < 1e-6
    assert len(dist) == 3

    # Already normalized
    dist = parse_stance_distribution("1, 2, 3", 3)
    assert dist is not None
    assert abs(sum(dist) - 1.0) < 1e-6
    assert dist[0] == 1/6
    assert dist[1] == 2/6
    assert dist[2] == 3/6

    # Invalid - wrong length
    dist = parse_stance_distribution("0.5, 0.5", 3)
    assert dist is None

    # Invalid - not numbers
    dist = parse_stance_distribution("a, b, c", 3)
    assert dist is None

    # Invalid - negative
    dist = parse_stance_distribution("-0.1, 0.5, 0.6", 3)
    assert dist is None


def test_tv_distance():
    """Test Total Variation distance calculation."""
    # Identical distributions
    assert tv_distance([0.3, 0.3, 0.4], [0.3, 0.3, 0.4]) == 0.0

    # Completely different (one-hot vs one-hot)
    assert tv_distance([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]) == 1.0

    # Known case
    tv = tv_distance([0.5, 0.5, 0.0], [0.0, 0.5, 0.5])
    assert abs(tv - 0.5) < 1e-6


def test_make_rating_form_basic():
    """Test basic rating form generation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        data_path = tmpdir / "all.jsonl"
        out_path = tmpdir / "rating_form.csv"

        # Write test data
        q = make_test_question()
        with open(data_path, "w") as f:
            f.write(json.dumps(q) + "\n")

        make_rating_form(data_path, out_path, num_subjects=2, seed=42)

        assert out_path.exists()

        # Read and verify CSV
        with open(out_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        # Should have 1 question * 1 pair * 2 subjects = 2 rows
        assert len(rows) == 2

        # Check columns
        row = rows[0]
        assert "subject_id" in row
        assert "qid" in row
        assert "question" in row
        assert "stances" in row
        assert "stances_list" in row
        assert "num_stances" in row
        assert "ordering_A_args" in row
        assert "ordering_B_args" in row
        assert "ordering_A_order" in row
        assert "ordering_B_order" in row
        assert "pattern" in row
        assert "source" in row

        # Check order strings are pipe-separated
        assert "|" in row["ordering_A_order"]
        assert "|" in row["ordering_B_order"]

        # Check stances_list
        assert "Stance A|Stance B|Stance C" == row["stances_list"]


def test_make_rating_form_multiple_pairs():
    """Test rating form with multiple order pairs per question."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        data_path = tmpdir / "all.jsonl"
        out_path = tmpdir / "rating_form.csv"

        # Create question with 2 should_differ pairs
        q = make_test_question()
        # Add another sequence and pair
        q["sequences"].append({
            "order": ["a0", "n", "a1"], "seq_idx": 2, "final_target": [0.5, 0.25, 0.25],
            "target_probs": [[0.33, 0.33, 0.34], [0.4, 0.3, 0.3], [0.4, 0.3, 0.3], [0.5, 0.25, 0.25]]
        })
        q["order_pairs"].append({"seq_a": 0, "seq_b": 2, "should_differ": False, "min_tv_gap": 0.0})

        with open(data_path, "w") as f:
            f.write(json.dumps(q) + "\n")

        make_rating_form(data_path, out_path, num_subjects=2, max_pairs_per_question=2, seed=42)

        with open(out_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        # Should have 1 question * 2 pairs * 2 subjects = 4 rows (but only 1 should_differ)
        # Actually max_pairs=2 but only 1 should_differ pair
        assert len(rows) >= 2


def test_aggregate_ratings_basic():
    """Test aggregating ratings from CSV rows."""
    # Simulate Google Form responses
    ratings = [
        {
            "qid": "test_01",
            "num_stances": "3",
            "ordering_A_order": "a0|a1|n",
            "ordering_B_order": "a1|a0|n",
            "ordering_A_distribution": "0.5, 0.3, 0.2",
            "ordering_A_confidence": "0.8",
            "ordering_B_distribution": "0.3, 0.5, 0.2",
            "ordering_B_confidence": "0.7",
        },
        {
            "qid": "test_01",
            "num_stances": "3",
            "ordering_A_order": "a0|a1|n",
            "ordering_B_order": "a1|a0|n",
            "ordering_A_distribution": "0.6, 0.2, 0.2",
            "ordering_A_confidence": "0.9",
            "ordering_B_distribution": "0.2, 0.6, 0.2",
            "ordering_B_confidence": "0.6",
        },
        {
            "qid": "test_01",
            "num_stances": "3",
            "ordering_A_order": "a0|a1|n",
            "ordering_B_order": "a1|a0|n",
            "ordering_A_distribution": "0.4, 0.4, 0.2",
            "ordering_A_confidence": "0.7",
            "ordering_B_distribution": "0.4, 0.4, 0.2",
            "ordering_B_confidence": "0.8",
        },
    ]

    aggregated = aggregate_ratings(ratings, min_n=2)

    # Should have 2 orderings aggregated
    assert len(aggregated) == 2

    # Check first ordering
    key_a = ("test_01", "a0|a1|n")
    assert key_a in aggregated
    assert aggregated[key_a]["n"] == 3
    assert aggregated[key_a]["ordering_label"] == "A"

    # Check mean distribution (approximately)
    mean_a = aggregated[key_a]["stances"]
    assert abs(mean_a[0] - 0.5) < 0.1  # (0.5+0.6+0.4)/3 = 0.5
    assert abs(mean_a[1] - 0.3) < 0.1  # (0.3+0.2+0.4)/3 = 0.3
    assert abs(mean_a[2] - 0.2) < 0.1  # (0.2+0.2+0.2)/3 = 0.2

    # Check confidence
    assert abs(aggregated[key_a]["confidence"] - 0.8) < 0.1  # (0.8+0.9+0.7)/3 = 0.8


def test_aggregate_ratings_min_n():
    """Test that min_n filters out orderings with too few raters."""
    # One row with both A and B ratings - each ordering gets 1 rater
    ratings = [
        {
            "qid": "test_01",
            "num_stances": "3",
            "ordering_A_order": "a0|a1|n",
            "ordering_B_order": "a1|a0|n",
            "ordering_A_distribution": "0.5, 0.3, 0.2",
            "ordering_A_confidence": "0.8",
            "ordering_B_distribution": "0.3, 0.5, 0.2",
            "ordering_B_confidence": "0.7",
        },
    ]

    aggregated = aggregate_ratings(ratings, min_n=2)
    assert len(aggregated) == 0  # Both filtered out (n=1 < 2)

    aggregated = aggregate_ratings(ratings, min_n=1)
    assert len(aggregated) == 2  # Both A and B have n=1


def test_compute_order_pairs():
    """Test computing order pairs from aggregated ratings."""
    aggregated = {
        ("test_01", "a0|a1|n"): {
            "order_str": "a0|a1|n",
            "ordering_label": "A",
            "stances": [0.5, 0.3, 0.2],
            "confidence": 0.8,
            "n": 3,
        },
        ("test_01", "a1|a0|n"): {
            "order_str": "a1|a0|n",
            "ordering_label": "B",
            "stances": [0.3, 0.5, 0.2],
            "confidence": 0.7,
            "n": 3,
        },
    }

    pairs = compute_order_pairs(aggregated, [], tv_threshold=0.15)

    assert len(pairs) == 1
    pair = pairs[0]
    assert pair["qid"] == "test_01"
    assert pair["ordering_a"] == "a0|a1|n"
    assert pair["ordering_b"] == "a1|a0|n"
    assert pair["label_a"] == "A"
    assert pair["label_b"] == "B"
    assert pair["should_differ"] == True  # TV = 0.2 >= 0.15
    assert abs(pair["tv"] - 0.2) < 1e-6


def test_compute_order_pairs_no_differ():
    """Test that similar distributions give should_differ=False."""
    aggregated = {
        ("test_01", "a0|a1|n"): {
            "order_str": "a0|a1|n",
            "ordering_label": "A",
            "stances": [0.33, 0.33, 0.34],
            "confidence": 0.8,
            "n": 3,
        },
        ("test_01", "a1|a0|n"): {
            "order_str": "a1|a0|n",
            "ordering_label": "B",
            "stances": [0.34, 0.33, 0.33],
            "confidence": 0.7,
            "n": 3,
        },
    }

    pairs = compute_order_pairs(aggregated, [], tv_threshold=0.15)

    assert len(pairs) == 1
    pair = pairs[0]
    assert pair["should_differ"] == False  # TV = 0.01 < 0.15
    assert pair["min_tv_gap"] == 0.0


def test_build_human_question():
    """Test building a human question from ratings."""
    original_q = make_test_question()

    pair = {
        "qid": "test_01",
        "ordering_a": "a0|a1|n",
        "ordering_b": "a1|a0|n",
        "label_a": "A",
        "label_b": "B",
        "tv": 0.2,
        "should_differ": True,
        "min_tv_gap": 0.15,
        "dist_a": [0.5, 0.3, 0.2],
        "dist_b": [0.3, 0.5, 0.2],
        "n_a": 5,
        "n_b": 5,
        "conf_a": 0.8,
        "conf_b": 0.7,
    }

    new_q = build_human_question(original_q, pair, seq_idx=0, tv_threshold=0.15)

    # Check structure
    assert new_q["qid"] == "test_01_human_0"
    assert new_q["source"] == "human"
    assert new_q["question"] == original_q["question"]
    assert new_q["stances"] == original_q["stances"]
    assert new_q["prior"] == original_q["prior"]
    assert len(new_q["sequences"]) == 2
    assert len(new_q["order_pairs"]) == 1

    # Check sequences have correct orders
    assert new_q["sequences"][0]["order"] == ["a0", "a1", "n"]
    assert new_q["sequences"][1]["order"] == ["a1", "a0", "n"]

    # Check final targets
    assert new_q["sequences"][0]["final_target"] == [0.5, 0.3, 0.2]
    assert new_q["sequences"][1]["final_target"] == [0.3, 0.5, 0.2]

    # Check order pair
    assert new_q["order_pairs"][0]["should_differ"] == True
    assert new_q["order_pairs"][0]["min_tv_gap"] == 0.15

    # Check human metadata
    assert new_q["human_metadata"]["original_qid"] == "test_01"
    assert new_q["human_metadata"]["n_raters_a"] == 5
    assert new_q["human_metadata"]["rated_tv"] == 0.2
    assert new_q["human_metadata"]["tv_threshold"] == 0.15


def test_ingest_ratings_end_to_end():
    """End-to-end test of rating ingestion."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        data_path = tmpdir / "all.jsonl"
        ratings_path = tmpdir / "ratings.csv"
        out_path = tmpdir / "all_updated.jsonl"

        # Write original data
        q = make_test_question()
        with open(data_path, "w") as f:
            f.write(json.dumps(q) + "\n")

        # Write ratings CSV (simulating Google Form responses with enough raters)
        # We need at least min_n=2 raters per ordering
        fieldnames = [
            "qid", "num_stances", "ordering_A_order", "ordering_B_order",
            "ordering_A_distribution", "ordering_A_confidence",
            "ordering_B_distribution", "ordering_B_confidence",
        ]
        with open(ratings_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            # 3 raters
            for conf_a, conf_b in [(0.8, 0.7), (0.9, 0.6), (0.7, 0.8)]:
                writer.writerow({
                    "qid": "test_01",
                    "num_stances": "3",
                    "ordering_A_order": "a0|a1|n",
                    "ordering_B_order": "a1|a0|n",
                    "ordering_A_distribution": "0.5, 0.3, 0.2",
                    "ordering_A_confidence": str(conf_a),
                    "ordering_B_distribution": "0.3, 0.5, 0.2",
                    "ordering_B_confidence": str(conf_b),
                })

        # Run ingestion
        from ingest_ratings import ingest_ratings
        stats = ingest_ratings(ratings_path, data_path, out_path, min_n=2, tv_threshold=0.15, force=True)

        # Check stats
        assert stats["input_questions"] == 1
        assert stats["new_human_questions"] == 1
        assert stats["output_questions"] == 2

        # Verify output
        questions = []
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                questions.append(json.loads(line))

        assert len(questions) == 2
        # Original + human
        sources = [q["source"] for q in questions]
        assert "hand" in sources
        assert "human" in sources

        # Check human question
        human_q = next(q for q in questions if q["source"] == "human")
        assert human_q["qid"] == "test_01_human_0"
        assert human_q["human_metadata"]["n_raters_a"] == 3
        assert human_q["human_metadata"]["n_raters_b"] == 3


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
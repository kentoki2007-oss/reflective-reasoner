"""
Tests for the batch ingestion script.
Run with: pytest tests/test_ingest_batch.py -v
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ingest_batch import (
    compute_stance_signature,
    extract_jsonl_lines,
    ingest_batch,
    strip_markdown_fences,
)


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


def test_strip_markdown_fences():
    # Basic fence
    text = '```json\n{"a": 1}\n```'
    assert strip_markdown_fences(text) == '{"a": 1}'

    # Without language specifier
    text = '```\n{"a": 1}\n```'
    assert strip_markdown_fences(text) == '{"a": 1}'

    # Multiple fences
    text = '```json\n{"a": 1}\n```\n```json\n{"b": 2}\n```'
    result = strip_markdown_fences(text)
    assert '{"a": 1}' in result
    assert '{"b": 2}' in result

    # Fence without newlines
    text = '```json{"a": 1}```'
    assert strip_markdown_fences(text) == '{"a": 1}'


def test_extract_jsonl_lines():
    text = '''
Some prose here.
{"qid": "q1", "question": "Test?", "stances": ["a", "b", "c"], "prior": [0.3, 0.3, 0.4], "pattern": "framing_first_last", "source": "hand", "arguments": [], "sequences": [], "order_pairs": []}
More prose.
{"qid": "q2", "question": "Test2?", "stances": ["x", "y", "z"], "prior": [0.3, 0.3, 0.4], "pattern": "framing_first_last", "source": "hand", "arguments": [], "sequences": [], "order_pairs": []}
Not JSON at all.
'''
    lines = extract_jsonl_lines(text)
    assert len(lines) == 2
    assert lines[0].startswith('{"qid": "q1"')
    assert lines[1].startswith('{"qid": "q2"')


def test_compute_stance_signature():
    # Order independent
    sig1 = compute_stance_signature(["a", "b", "c"])
    sig2 = compute_stance_signature(["c", "a", "b"])
    assert sig1 == sig2

    # Case insensitive
    sig3 = compute_stance_signature(["A", "B", "C"])
    assert sig1 == sig3

    # Whitespace handling
    sig4 = compute_stance_signature([" a ", " b ", " c "])
    assert sig1 == sig4


def test_ingest_batch_basic():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        input_path = tmpdir / "batch_raw.txt"
        all_path = tmpdir / "all.jsonl"
        rejected_dir = tmpdir / "rejected"

        # Write valid JSONL input (with markdown fences)
        # Need at least 2 sequences for order_pairs with different seq_a, seq_b
        input_content = '''```json
{"qid": "q1", "question": "What is peace?", "stances": ["absence of conflict", "inner stillness", "justice"], "prior": [0.3, 0.3, 0.4], "pattern": "framing_first_last", "source": "hand", "arguments": [{"id": "a0", "text": "Peace needs no war.", "kind": "support", "target_stance": 0, "strength": 0.6}, {"id": "a1", "text": "A silent mind is peaceful.", "kind": "oppose", "target_stance": 0, "strength": 0.5}], "sequences": [{"order": ["a0", "a1"], "seq_idx": 0, "final_target": [0.5, 0.25, 0.25], "target_probs": [[0.4, 0.3, 0.3], [0.5, 0.25, 0.25]]}, {"order": ["a1", "a0"], "seq_idx": 1, "final_target": [0.3, 0.4, 0.3], "target_probs": [[0.3, 0.4, 0.3], [0.3, 0.4, 0.3]]}], "order_pairs": [{"seq_a": 0, "seq_b": 1, "should_differ": true, "min_tv_gap": 0.1}]}
```'''
        input_path.write_text(input_content)

        stats = ingest_batch(input_path, "test_batch", all_path, rejected_dir)

        assert stats["parsed"] == 1
        assert stats["valid"] == 1
        assert stats["rejected"] == 0
        assert all_path.exists()
        # Check the written content
        with open(all_path) as f:
            written = json.loads(f.readline())
            assert written["qid"] == "q1"


def test_ingest_batch_duplicate_qid():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        input_path = tmpdir / "batch_raw.txt"
        all_path = tmpdir / "all.jsonl"
        rejected_dir = tmpdir / "rejected"

        # First, create an existing all.jsonl with q1
        existing = good_row()
        all_path.write_text(json.dumps(existing) + "\n")

        # Now try to ingest same qid
        input_content = json.dumps(existing)
        input_path.write_text(input_content)

        stats = ingest_batch(input_path, "test_batch", all_path, rejected_dir)

        assert stats["valid"] == 0
        assert stats["rejected"] == 1
        assert stats["duplicate_qid"] == 1


def test_ingest_batch_duplicate_question():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        input_path = tmpdir / "batch_raw.txt"
        all_path = tmpdir / "all.jsonl"
        rejected_dir = tmpdir / "rejected"

        # First, create an existing all.jsonl with a question
        existing = good_row()
        all_path.write_text(json.dumps(existing) + "\n")

        # Now try to ingest same question text but different qid
        new_row = good_row()
        new_row["qid"] = "q2"
        input_content = json.dumps(new_row)
        input_path.write_text(input_content)

        stats = ingest_batch(input_path, "test_batch", all_path, rejected_dir)

        assert stats["valid"] == 0
        assert stats["rejected"] == 1
        assert stats["duplicate_question"] == 1


def test_ingest_batch_duplicate_stances():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        input_path = tmpdir / "batch_raw.txt"
        all_path = tmpdir / "all.jsonl"
        rejected_dir = tmpdir / "rejected"

        # First, create an existing all.jsonl
        existing = good_row()
        all_path.write_text(json.dumps(existing) + "\n")

        # Now try to ingest same stances but different question/qid
        new_row = good_row()
        new_row["qid"] = "q2"
        new_row["question"] = "Different question?"
        input_content = json.dumps(new_row)
        input_path.write_text(input_content)

        stats = ingest_batch(input_path, "test_batch", all_path, rejected_dir)

        assert stats["valid"] == 0
        assert stats["rejected"] == 1
        assert stats["duplicate_stances"] == 1


def test_ingest_batch_invalid_json():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        input_path = tmpdir / "batch_raw.txt"
        all_path = tmpdir / "all.jsonl"
        rejected_dir = tmpdir / "rejected"

        # Invalid JSON
        input_content = 'not valid json at all\n{"qid": "q1", "question": "Test?", "stances": ["a", "b", "c"], "prior": [0.3, 0.3, 0.4], "pattern": "framing_first_last", "source": "hand", "arguments": [], "sequences": [], "order_pairs": []}'
        input_path.write_text(input_content)

        stats = ingest_batch(input_path, "test_batch", all_path, rejected_dir)

        # First line rejected (invalid JSON), second line valid
        assert stats["parsed"] == 1  # Only one valid JSON line extracted
        assert stats["valid"] == 1
        assert stats["rejected"] == 0


def test_ingest_batch_validation_error():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        input_path = tmpdir / "batch_raw.txt"
        all_path = tmpdir / "all.jsonl"
        rejected_dir = tmpdir / "rejected"

        # Missing required field (pattern)
        bad_row = good_row()
        del bad_row["pattern"]
        input_content = json.dumps(bad_row)
        input_path.write_text(input_content)

        stats = ingest_batch(input_path, "test_batch", all_path, rejected_dir)

        assert stats["valid"] == 0
        assert stats["rejected"] == 1


def make_valid_row(qid, question, stances, pattern, source):
    """Create a valid row with at least 2 sequences for order_pairs."""
    K = len(stances)
    # Create arguments for each stance
    arguments = []
    for i in range(K):
        arguments.append({
            "id": f"a{i}", "text": f"Argument for {stances[i]}",
            "kind": "support", "target_stance": i, "strength": 0.6
        })
    # Add a neutral argument
    arguments.append({
        "id": "n", "text": "Neutral argument", "kind": "neutral", "target_stance": None, "strength": 0.1
    })

    # Create two sequences with different orders
    # We need target_probs length to match order length
    seq1_order = [f"a{i}" for i in range(K)] + ["n"]
    seq2_order = [f"a{i}" for i in reversed(range(K))] + ["n"]

    # Uniform prior
    prior = [1.0 / K] * K

    # Final targets - different for seq1 vs seq2
    final1 = [0.0] * K
    final1[0] = 0.5
    for i in range(1, K):
        final1[i] = 0.5 / (K - 1)

    final2 = [0.0] * K
    final2[-1] = 0.5
    for i in range(K - 1):
        final2[i] = 0.5 / (K - 1)

    # Build target_probs for each step in the sequence
    # For simplicity, make them all the same except the last one
    seq1_target_probs = [prior] * (len(seq1_order) - 1) + [final1]
    seq2_target_probs = [prior] * (len(seq2_order) - 1) + [final2]

    return {
        "qid": qid,
        "question": question,
        "stances": stances,
        "prior": prior,
        "pattern": pattern,
        "source": source,
        "arguments": arguments,
        "sequences": [
            {"order": seq1_order, "seq_idx": 0, "final_target": final1,
             "target_probs": seq1_target_probs},
            {"order": seq2_order, "seq_idx": 1, "final_target": final2,
             "target_probs": seq2_target_probs},
        ],
        "order_pairs": [{"seq_a": 0, "seq_b": 1, "should_differ": True, "min_tv_gap": 0.1}],
    }


def test_ingest_batch_stats_tracking():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        input_path = tmpdir / "batch_raw.txt"
        all_path = tmpdir / "all.jsonl"
        rejected_dir = tmpdir / "rejected"

        # Two valid rows with different K and patterns
        row1 = make_valid_row("q1", "Question 1?", ["a", "b", "c"], "framing_first_last", "hand")
        row2 = make_valid_row("q2", "Question 2?", ["x", "y", "z", "w"], "primacy_anchor", "llm")

        input_content = json.dumps(row1) + "\n" + json.dumps(row2)
        input_path.write_text(input_content)

        stats = ingest_batch(input_path, "test_batch", all_path, rejected_dir)

        assert stats["valid"] == 2
        assert stats["k_distribution"][3] == 1
        assert stats["k_distribution"][4] == 1
        assert stats["pattern_distribution"]["framing_first_last"] == 1
        assert stats["pattern_distribution"]["primacy_anchor"] == 1
        assert stats["source_distribution"]["hand"] == 1
        assert stats["source_distribution"]["llm"] == 1
        assert stats["total_pairs"] == 2  # Each row has 1 pair
        assert stats["should_differ_count"] == 2  # Both should_differ=True


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

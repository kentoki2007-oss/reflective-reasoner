#!/usr/bin/env python3
"""
Export questions with two argument orderings per row for human rating.

This script reads data/all.jsonl and creates a CSV ready for a Google Form.
Each row contains a question with two argument orderings (A-then-B vs B-then-A),
randomized between subjects. Raters provide their final stance and confidence
for each ordering.

Usage:
    python scripts/make_rating_form.py --data data/all.jsonl --out data/rating_form.csv --subjects 10
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any


def load_questions(data_path: Path) -> list[dict[str, Any]]:
    """Load all questions from JSONL file."""
    questions = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def extract_order_pairs(question: dict) -> list[dict]:
    """Extract order pairs that should differ from the question."""
    pairs = []
    for pair in question.get("order_pairs", []):
        if pair.get("should_differ", False):
            seq_a_idx = pair["seq_a"]
            seq_b_idx = pair["seq_b"]
            if seq_a_idx < len(question["sequences"]) and seq_b_idx < len(question["sequences"]):
                seq_a = question["sequences"][seq_a_idx]
                seq_b = question["sequences"][seq_b_idx]
                pairs.append({
                    "seq_a": seq_a,
                    "seq_b": seq_b,
                    "min_tv_gap": pair.get("min_tv_gap", 0.1),
                })
    return pairs


def format_stances(stances: list[str]) -> str:
    """Format stances as a numbered list for the form."""
    return "\n".join(f"{i+1}. {s}" for i, s in enumerate(stances))


def format_arguments(question: dict, order: list[str]) -> str:
    """Format arguments in the given order for the form."""
    arg_map = {arg["id"]: arg for arg in question["arguments"]}
    lines = []
    for i, arg_id in enumerate(order):
        arg = arg_map[arg_id]
        kind_label = {"support": "supports", "oppose": "opposes", "neutral": "neutral on"}[arg["kind"]]
        target = f" (stance {arg['target_stance']+1})" if arg["target_stance"] is not None else ""
        lines.append(f"{i+1}. {arg['text']} [{kind_label}{target}]")
    return "\n".join(lines)


def make_rating_form(
    data_path: Path,
    out_path: Path,
    num_subjects: int = 10,
    min_pairs_per_question: int = 1,
    max_pairs_per_question: int = 2,
    seed: int = 42,
) -> None:
    """
    Create a rating form CSV.

    Args:
        data_path: Path to data/all.jsonl
        out_path: Output CSV path
        num_subjects: Number of subjects (randomization groups)
        min_pairs_per_question: Minimum order pairs per question
        max_pairs_per_question: Maximum order pairs per question
        seed: Random seed for reproducibility
    """
    random.seed(seed)

    questions = load_questions(data_path)
    print(f"Loaded {len(questions)} questions")

    # Filter questions that have at least one should_differ pair
    valid_questions = []
    for q in questions:
        pairs = extract_order_pairs(q)
        if len(pairs) >= min_pairs_per_question:
            valid_questions.append((q, pairs[:max_pairs_per_question]))

    print(f"Valid questions with >= {min_pairs_per_question} should_differ pairs: {len(valid_questions)}")

    if not valid_questions:
        print("No valid questions found!")
        return

    # Create CSV rows - one per subject per pair per question
    rows = []

    for q, pairs in valid_questions:
        for pair in pairs:
            seq_a = pair["seq_a"]
            seq_b = pair["seq_b"]

            # Create one row per subject for this pair
            for subject_idx in range(num_subjects):
                # Randomly assign which ordering is "A" and which is "B" for this subject
                # This controls for presentation order effects
                if subject_idx % 2 == 0:
                    order_a = seq_a["order"]
                    order_b = seq_b["order"]
                    label_a = "A"
                    label_b = "B"
                else:
                    order_a = seq_b["order"]
                    order_b = seq_a["order"]
                    label_a = "B"
                    label_b = "A"

                # Format for CSV - include raw order strings for mapping in ingest_ratings
                order_a_str = "|".join(order_a)
                order_b_str = "|".join(order_b)

                row = {
                    "subject_id": subject_idx + 1,
                    "qid": q["qid"],
                    "question": q["question"],
                    "stances": format_stances(q["stances"]),
                    "stances_list": "|".join(q["stances"]),  # For reference
                    "num_stances": len(q["stances"]),
                    f"ordering_{label_a}_args": format_arguments(q, order_a),
                    f"ordering_{label_b}_args": format_arguments(q, order_b),
                    f"ordering_{label_a}_order": order_a_str,  # Raw order for mapping
                    f"ordering_{label_b}_order": order_b_str,  # Raw order for mapping
                    "pair_min_tv_gap": pair["min_tv_gap"],
                    "pattern": q.get("pattern", "unknown"),
                    "source": q.get("source", "unknown"),
                }
                rows.append(row)

    # Write CSV
    if rows:
        fieldnames = list(rows[0].keys())
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Written {len(rows)} rows to {out_path}")
        print(f"Subjects: {num_subjects}, Questions: {len(valid_questions)}")
    else:
        print("No rows to write!")


def main():
    parser = argparse.ArgumentParser(
        description="Create a rating form CSV for human evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python scripts/make_rating_form.py --data data/all.jsonl --out data/rating_form.csv

  # With 20 subjects and up to 2 pairs per question
  python scripts/make_rating_form.py --data data/all.jsonl --out data/rating_form.csv --subjects 20 --max-pairs 2
"""
    )
    parser.add_argument("--data", type=Path, default=Path("data/all.jsonl"), help="Path to data/all.jsonl")
    parser.add_argument("--out", type=Path, default=Path("data/rating_form.csv"), help="Output CSV path")
    parser.add_argument("--subjects", type=int, default=10, help="Number of subjects (randomization groups)")
    parser.add_argument("--min-pairs", type=int, default=1, help="Minimum order pairs per question")
    parser.add_argument("--max-pairs", type=int, default=2, help="Maximum order pairs per question")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    if not args.data.exists():
        print(f"Error: Data file not found: {args.data}", file=sys.stderr)
        sys.exit(1)

    make_rating_form(
        args.data,
        args.out,
        num_subjects=args.subjects,
        min_pairs_per_question=args.min_pairs,
        max_pairs_per_question=args.max_pairs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
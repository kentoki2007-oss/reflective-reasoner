#!/usr/bin/env python3
"""
Create fixed train/val/test splits for the dataset.

This script reads data/all.jsonl and creates a stratified split by pattern and topic.
The test split is NEVER used for selection - it's only for final evaluation.

Usage:
    python scripts/create_splits.py --min-questions 40 --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def load_questions(data_path: Path) -> list[dict[str, Any]]:
    """Load all questions from JSONL file."""
    questions = []
    with open(data_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def extract_topic(question: str) -> str:
    """Extract a rough topic from the question text for stratification."""
    # Simple keyword-based topic extraction
    q_lower = question.lower()
    if any(w in q_lower for w in ["exist", "why", "universe", "reality", "being"]):
        return "existence"
    elif any(w in q_lower for w in ["love", "relationship", "partner", "marriage"]):
        return "love"
    elif any(w in q_lower for w in ["grief", "loss", "death", "bereave", "mourn"]):
        return "grief"
    elif any(w in q_lower for w in ["die", "mortality", "meaning", "life"]):
        return "mortality"
    elif any(w in q_lower for w in ["tech", "progress", "innovation", "ai", "technology"]):
        return "technology"
    elif any(w in q_lower for w in ["peace", "war", "conflict"]):
        return "peace"
    elif any(w in q_lower for w in ["justice", "fair", "ethic", "moral"]):
        return "ethics"
    elif any(w in q_lower for w in ["free will", "choice", "determin"]):
        return "free_will"
    elif any(w in q_lower for w in ["conscious", "mind", "qualia"]):
        return "consciousness"
    elif any(w in q_lower for w in ["god", "religion", "faith", "divine"]):
        return "religion"
    else:
        return "other"


def create_stratified_splits(
    questions: list[dict[str, Any]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[str]]:
    """
    Create stratified splits by pattern and topic.

    Returns dict with 'train', 'val', 'test' keys containing qid lists.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    np.random.seed(seed)

    # Group by (pattern, topic)
    groups = defaultdict(list)
    for q in questions:
        pattern = q.get("pattern", "unknown")
        topic = extract_topic(q["question"])
        groups[(pattern, topic)].append(q["qid"])

    train_qids = []
    val_qids = []
    test_qids = []

    for (pattern, topic), qids in groups.items():
        np.random.shuffle(qids)
        n = len(qids)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        # Remaining goes to test

        train_qids.extend(qids[:n_train])
        val_qids.extend(qids[n_train:n_train + n_val])
        test_qids.extend(qids[n_train + n_val:])

    return {
        "train": train_qids,
        "val": val_qids,
        "test": test_qids,
        "metadata": {
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "seed": seed,
            "n_questions": len(questions),
            "n_train": len(train_qids),
            "n_val": len(val_qids),
            "n_test": len(test_qids),
            "patterns": list(set(q.get("pattern", "unknown") for q in questions)),
            "topics": list(set(extract_topic(q["question"]) for q in questions)),
        }
    }


def main():
    parser = argparse.ArgumentParser(description="Create fixed train/val/test splits")
    parser.add_argument("--data", type=Path, default=Path("data/all.jsonl"),
                        help="Path to data/all.jsonl")
    parser.add_argument("--out", type=Path, default=Path("data/splits.json"),
                        help="Output path for splits.json")
    parser.add_argument("--train-ratio", type=float, default=0.7,
                        help="Train split ratio (default 0.7)")
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="Validation split ratio (default 0.15)")
    parser.add_argument("--test-ratio", type=float, default=0.15,
                        help="Test split ratio (default 0.15)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default 42)")
    parser.add_argument("--min-questions", type=int, default=40,
                        help="Minimum questions required (default 40)")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing splits.json")

    args = parser.parse_args()

    if not args.data.exists():
        print(f"Error: Data file not found: {args.data}", file=sys.stderr)
        sys.exit(1)

    if args.out.exists() and not args.force:
        print(f"Error: Splits file already exists: {args.out}", file=sys.stderr)
        print("Use --force to overwrite.", file=sys.stderr)
        sys.exit(1)

    questions = load_questions(args.data)
    print(f"Loaded {len(questions)} questions")

    if len(questions) < args.min_questions:
        print(f"Warning: Only {len(questions)} questions, minimum is {args.min_questions}")
        print("Creating splits anyway, but results may not be statistically meaningful.")

    splits = create_stratified_splits(
        questions,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    # Print summary
    print(f"\nSplit summary:")
    print(f"  Train: {splits['metadata']['n_train']} questions")
    print(f"  Val:   {splits['metadata']['n_val']} questions")
    print(f"  Test:  {splits['metadata']['n_test']} questions")
    print(f"  Patterns: {splits['metadata']['patterns']}")
    print(f"  Topics: {splits['metadata']['topics']}")

    # Save
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(splits, f, indent=2)

    print(f"\nSaved splits to {args.out}")


if __name__ == "__main__":
    main()
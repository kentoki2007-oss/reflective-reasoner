#!/usr/bin/env python3
"""
Ingest human ratings from Google Form CSV into data/all.jsonl.

This script:
1. Reads ratings CSV (from make_rating_form.py + Google Form responses)
2. Aggregates ratings into per-ordering stance distributions
3. Writes new question/sequence rows with source: "human"
4. Target beliefs and should_differ labels derived from rated TV gap with minimum-N threshold
5. Keeps human-labeled rows identifiable for separate evaluation

Usage:
    python scripts/ingest_ratings.py --ratings data/ratings.csv --data data/all.jsonl --out data/all.jsonl --min-n 3
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL file."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: list[dict], path: Path) -> None:
    """Save JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in data:
            f.write(json.dumps(row) + "\n")


def load_ratings(csv_path: Path) -> list[dict]:
    """Load ratings from CSV."""
    ratings = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ratings.append(row)
    return ratings


def parse_stance_distribution(text: str, num_stances: int) -> list[float] | None:
    """Parse a stance distribution from rater input.

    Expected format: "0.3, 0.3, 0.4" or similar comma-separated values.
    """
    try:
        parts = [float(x.strip()) for x in text.split(",")]
        if len(parts) != num_stances:
            return None
        # Reject negative values
        if any(p < 0 for p in parts):
            return None
        # Normalize to sum to 1
        total = sum(parts)
        if total <= 0:
            return None
        return [p / total for p in parts]
    except (ValueError, AttributeError):
        return None


def tv_distance(p: list[float], q: list[float]) -> float:
    """Compute Total Variation distance between two distributions."""
    return 0.5 * sum(abs(x - y) for x, y in zip(p, q))


def aggregate_ratings(
    ratings: list[dict],
    min_n: int = 3,
    tv_threshold: float = 0.15,
) -> dict[str, dict]:
    """
    Aggregate ratings by (qid, ordering).

    The CSV from make_rating_form.py has columns:
    - ordering_A_order, ordering_B_order: raw argument ID strings (e.g., "a0|a1|n")
    - ordering_A_distribution, ordering_B_distribution: rater's stance distribution (from Google Form)
    - ordering_A_confidence, ordering_B_confidence: rater's confidence (from Google Form)

    Returns dict mapping (qid, order_str) -> {
        'order_str': str,           # raw order string (e.g., "a0|a1|n")
        'ordering_label': str,      # "A" or "B" (presentation label)
        'stances': list[float],     # mean stance distribution
        'confidence': float,        # mean confidence
        'n': int,                   # number of raters
        'individual': list[dict]    # individual ratings
    }
    """
    # Group by (qid, order_str) using the _order columns
    groups = defaultdict(list)

    for r in ratings:
        qid = r.get("qid", "").strip()
        if not qid:
            continue

        num_stances = int(r.get("num_stances", 3))

        # Find ordering columns by looking for _order keys
        for key, value in r.items():
            if key.startswith("ordering_") and key.endswith("_order"):
                ordering_label = key.replace("ordering_", "").replace("_order", "")
                order_str = value.strip()

                # Get the corresponding distribution and confidence from Google Form responses
                dist_key = f"ordering_{ordering_label}_distribution"
                conf_key = f"ordering_{ordering_label}_confidence"

                dist_text = r.get(dist_key, "").strip()
                conf_text = r.get(conf_key, "").strip()

                if not dist_text:
                    continue  # No rating provided for this ordering

                dist = parse_stance_distribution(dist_text, num_stances)
                if dist is None:
                    continue

                try:
                    confidence = float(conf_text) if conf_text else 0.5
                except ValueError:
                    confidence = 0.5

                groups[(qid, order_str)].append({
                    "ordering_label": ordering_label,
                    "distribution": dist,
                    "confidence": confidence,
                })

    # Aggregate
    aggregated = {}
    for (qid, order_str), ratings_list in groups.items():
        if len(ratings_list) < min_n:
            continue

        # Mean distribution
        num_stances = len(ratings_list[0]["distribution"])
        mean_dist = [0.0] * num_stances
        mean_conf = 0.0
        ordering_label = ratings_list[0]["ordering_label"]  # All should have same label

        for r in ratings_list:
            for i, v in enumerate(r["distribution"]):
                mean_dist[i] += v
            mean_conf += r["confidence"]

        mean_dist = [v / len(ratings_list) for v in mean_dist]
        mean_conf = mean_conf / len(ratings_list)

        aggregated[(qid, order_str)] = {
            "order_str": order_str,
            "ordering_label": ordering_label,
            "stances": mean_dist,
            "confidence": mean_conf,
            "n": len(ratings_list),
            "individual": ratings_list,
        }

    return aggregated


def compute_order_pairs(
    aggregated: dict,
    questions: list[dict],
    tv_threshold: float = 0.15,
) -> list[dict]:
    """
    Compute order pairs from aggregated ratings.

    For each qid, compare all pairs of orderings and determine should_differ
    based on TV distance.
    """
    # Group by qid
    by_qid = defaultdict(dict)
    for (qid, order_str), data in aggregated.items():
        by_qid[qid][order_str] = data

    pairs = []
    for qid, orderings in by_qid.items():
        if len(orderings) < 2:
            continue

        order_strs = list(orderings.keys())
        for i in range(len(order_strs)):
            for j in range(i + 1, len(order_strs)):
                order_a = order_strs[i]
                order_b = order_strs[j]

                dist_a = orderings[order_a]["stances"]
                dist_b = orderings[order_b]["stances"]

                tv = tv_distance(dist_a, dist_b)
                should_differ = tv >= tv_threshold

                pairs.append({
                    "qid": qid,
                    "ordering_a": order_a,
                    "ordering_b": order_b,
                    "label_a": orderings[order_a]["ordering_label"],
                    "label_b": orderings[order_b]["ordering_label"],
                    "tv": tv,
                    "should_differ": should_differ,
                    "min_tv_gap": tv_threshold if should_differ else 0.0,
                    "dist_a": dist_a,
                    "dist_b": dist_b,
                    "n_a": orderings[order_a]["n"],
                    "n_b": orderings[order_b]["n"],
                    "conf_a": orderings[order_a]["confidence"],
                    "conf_b": orderings[order_b]["confidence"],
                })

    return pairs


def build_human_question(
    original_q: dict,
    pair: dict,
    seq_idx: int = 0,
    tv_threshold: float = 0.15,
) -> dict:
    """
    Build a new question row from human ratings.

    Creates sequences for both orderings with target distributions from ratings.
    """
    qid = pair["qid"]

    K = len(original_q["stances"])

    # Create sequences with human-aggregated targets
    # The order strings are pipe-separated argument IDs
    order_a = pair["ordering_a"].split("|")
    order_b = pair["ordering_b"].split("|")

    # For target_probs, we need a list of distributions for each step
    # Since we only have the final distribution from raters, we interpolate
    # from prior to final_target over the sequence length.
    # target_probs[t] = distribution AFTER processing order[t]
    # Length must equal len(order) to pass validation.
    prior = original_q["prior"]
    dist_a = pair["dist_a"]
    dist_b = pair["dist_b"]

    def interpolate_target_probs(prior, final_target, length):
        """Create target_probs by linear interpolation from prior to final_target."""
        if length <= 1:
            return [final_target]
        target_probs = []
        for t in range(length):
            alpha = (t + 1) / length  # 1/length, 2/length, ..., 1.0
            interp = [(1 - alpha) * p + alpha * f for p, f in zip(prior, final_target)]
            # Normalize
            total = sum(interp)
            interp = [x / total for x in interp]
            target_probs.append(interp)
        return target_probs

    target_probs_a = interpolate_target_probs(prior, dist_a, len(order_a))
    target_probs_b = interpolate_target_probs(prior, dist_b, len(order_b))

    sequences = [
        {
            "order": order_a,
            "seq_idx": 0,
            "final_target": dist_a,
            "target_probs": target_probs_a,
        },
        {
            "order": order_b,
            "seq_idx": 1,
            "final_target": dist_b,
            "target_probs": target_probs_b,
        },
    ]

    # Create order pair
    order_pairs = [{
        "seq_a": 0,
        "seq_b": 1,
        "should_differ": pair["should_differ"],
        "min_tv_gap": pair["min_tv_gap"],
    }]

    # Build new question with human source
    new_q = {
        "qid": f"{qid}_human_{seq_idx}",
        "question": original_q["question"],
        "stances": original_q["stances"],
        "prior": original_q["prior"],
        "pattern": original_q.get("pattern", "unknown"),
        "source": "human",
        "arguments": original_q["arguments"],
        "sequences": sequences,
        "order_pairs": order_pairs,
        "human_metadata": {
            "original_qid": qid,
            "n_raters_a": pair["n_a"],
            "n_raters_b": pair["n_b"],
            "confidence_a": pair["conf_a"],
            "confidence_b": pair["conf_b"],
            "rated_tv": pair["tv"],
            "tv_threshold": tv_threshold,
            "label_a": pair.get("label_a", "A"),
            "label_b": pair.get("label_b", "B"),
        },
    }

    return new_q


def ingest_ratings(
    ratings_path: Path,
    data_path: Path,
    out_path: Path,
    min_n: int = 3,
    tv_threshold: float = 0.15,
    force: bool = False,
) -> dict[str, Any]:
    """
    Ingest human ratings into data/all.jsonl.

    Args:
        ratings_path: Path to Google Form responses CSV
        data_path: Path to existing data/all.jsonl
        out_path: Output path (can be same as data_path)
        min_n: Minimum raters per ordering
        tv_threshold: TV distance threshold for should_differ
        force: Overwrite output without confirmation

    Returns:
        Statistics dictionary
    """
    # Validate inputs
    if not ratings_path.exists():
        raise FileNotFoundError(f"Ratings file not found: {ratings_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    if out_path.exists() and not force:
        raise FileExistsError(f"Output file exists: {out_path}. Use --force to overwrite.")

    # Load existing data
    existing_questions = load_jsonl(data_path)
    existing_qids = {q["qid"] for q in existing_questions}
    questions_by_qid = {q["qid"]: q for q in existing_questions}

    # Load ratings
    ratings = load_ratings(ratings_path)
    print(f"Loaded {len(ratings)} rating rows")

    # Aggregate ratings
    aggregated = aggregate_ratings(ratings, min_n=min_n, tv_threshold=tv_threshold)
    print(f"Aggregated {len(aggregated)} (qid, ordering) pairs with n >= {min_n}")

    # Compute order pairs
    pairs = compute_order_pairs(aggregated, existing_questions, tv_threshold)
    print(f"Computed {len(pairs)} order pairs")

    # Build new human questions
    new_questions = []
    for i, pair in enumerate(pairs):
        if pair["qid"] not in questions_by_qid:
            print(f"Warning: Original question {pair['qid']} not found, skipping")
            continue

        original_q = questions_by_qid[pair["qid"]]
        new_q = build_human_question(original_q, pair, seq_idx=i, tv_threshold=tv_threshold)

        # Check for duplicate qid
        if new_q["qid"] in existing_qids:
            print(f"Warning: Duplicate qid {new_q['qid']}, skipping")
            continue

        new_questions.append(new_q)
        existing_qids.add(new_q["qid"])

    # Combine existing + new
    all_questions = existing_questions + new_questions

    # Save
    save_jsonl(all_questions, out_path)

    stats = {
        "input_questions": len(existing_questions),
        "rating_rows": len(ratings),
        "aggregated_pairs": len(aggregated),
        "order_pairs": len(pairs),
        "new_human_questions": len(new_questions),
        "output_questions": len(all_questions),
        "min_n": min_n,
        "tv_threshold": tv_threshold,
    }

    print(f"\nIngestion complete:")
    print(f"  Input questions:        {stats['input_questions']}")
    print(f"  Rating rows:            {stats['rating_rows']}")
    print(f"  Aggregated (n>={min_n}):   {stats['aggregated_pairs']}")
    print(f"  Order pairs:            {stats['order_pairs']}")
    print(f"  New human questions:    {stats['new_human_questions']}")
    print(f"  Output questions:       {stats['output_questions']}")
    print(f"  Saved to: {out_path}")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Ingest human ratings from Google Form into data/all.jsonl",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python scripts/ingest_ratings.py --ratings data/ratings.csv --data data/all.jsonl --out data/all.jsonl --force

  # With custom thresholds
  python scripts/ingest_ratings.py --ratings data/ratings.csv --data data/all.jsonl --out data/all.jsonl --min-n 5 --tv-threshold 0.2 --force
"""
    )
    parser.add_argument("--ratings", type=Path, required=True, help="Path to Google Form responses CSV")
    parser.add_argument("--data", type=Path, default=Path("data/all.jsonl"), help="Path to data/all.jsonl")
    parser.add_argument("--out", type=Path, default=Path("data/all.jsonl"), help="Output path")
    parser.add_argument("--min-n", type=int, default=3, help="Minimum raters per ordering")
    parser.add_argument("--tv-threshold", type=float, default=0.15, help="TV distance threshold for should_differ")
    parser.add_argument("--force", action="store_true", help="Overwrite output file")

    args = parser.parse_args()

    try:
        ingest_ratings(
            args.ratings,
            args.data,
            args.out,
            min_n=args.min_n,
            tv_threshold=args.tv_threshold,
            force=args.force,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
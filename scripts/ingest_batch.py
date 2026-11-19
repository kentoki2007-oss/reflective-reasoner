#!/usr/bin/env python3
"""
Batch ingestion script for Reflective Reasoner.

Reads raw LLM output, parses JSONL, validates rows, deduplicates,
flags near-duplicates, and appends valid rows to data/all.jsonl.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# Add parent directory to path for make_synthetic_data
sys.path.insert(0, str(Path(__file__).parent))
from make_synthetic_data import validate_row, ValidationResult, VALID_PATTERNS, VALID_SOURCES


def strip_markdown_fences(text: str) -> str:
    """Remove markdown code fences from text."""
    # Remove ```json ... ``` or ``` ... ``` fences
    text = re.sub(r"^```(?:json)?\s*\n", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n```\s*$", "", text, flags=re.MULTILINE)
    # Also handle fences without newlines
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
    return text


def extract_jsonl_lines(text: str) -> list[str]:
    """Extract JSONL lines from text, ignoring non-JSON lines."""
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Try to parse as JSON - if it works, it's a JSONL line
        try:
            json.loads(line)
            lines.append(line)
        except json.JSONDecodeError:
            # Not a valid JSON line, skip
            pass
    return lines


def compute_stance_signature(stances: list[str]) -> str:
    """Create a normalized signature for stance list for deduplication."""
    # Sort and join for order-independent comparison
    return "|".join(sorted(s.lower().strip() for s in stances))


def load_existing_data(all_path: Path) -> tuple[list[dict], set, set, set]:
    """Load existing data/all.jsonl and return questions, qids, question_texts, stance_signatures."""
    questions = []
    qids = set()
    question_texts = set()
    stance_signatures = set()

    if all_path.exists():
        with open(all_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    q = json.loads(line)
                    questions.append(q)
                    qids.add(q.get("qid", ""))
                    question_texts.add(q.get("question", "").lower().strip())
                    stance_signatures.add(compute_stance_signature(q.get("stances", [])))
                except json.JSONDecodeError:
                    pass
    return questions, qids, question_texts, stance_signatures


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def flag_near_duplicates(
    new_questions: list[dict],
    existing_questions: list[dict],
    model_name: str = "all-MiniLM-L6-v2",
    threshold: float = 0.9,
) -> dict[str, list[dict]]:
    """
    Flag near-duplicate questions using sentence-transformers embeddings.
    Returns dict mapping new qid to list of similar existing questions.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("Warning: sentence-transformers not installed, skipping near-duplicate detection")
        return {}

    model = SentenceTransformer(model_name)

    # Get embeddings for existing questions
    existing_texts = [q.get("question", "") for q in existing_questions]
    if not existing_texts:
        return {}

    existing_embeddings = model.encode(existing_texts, convert_to_numpy=True)

    # Get embeddings for new questions
    new_texts = [q.get("question", "") for q in new_questions]
    new_embeddings = model.encode(new_texts, convert_to_numpy=True)

    # Compare
    near_dups = {}
    for i, new_q in enumerate(new_questions):
        matches = []
        for j, existing_q in enumerate(existing_questions):
            sim = cosine_similarity(new_embeddings[i], existing_embeddings[j])
            if sim > threshold:
                matches.append({
                    "existing_qid": existing_q.get("qid"),
                    "existing_question": existing_q.get("question"),
                    "similarity": round(sim, 4),
                })
        if matches:
            near_dups[new_q.get("qid", "")] = matches

    return near_dups


def ingest_batch(
    input_path: Path,
    batch_name: str,
    all_path: Path = Path("data/all.jsonl"),
    rejected_dir: Path = Path("data/rejected"),
    near_dup_threshold: float = 0.9,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> dict[str, Any]:
    """
    Ingest a batch of LLM-generated data.

    Args:
        input_path: Path to raw LLM output file
        batch_name: Name for this batch (used for rejected file)
        all_path: Path to data/all.jsonl to append to
        rejected_dir: Directory for rejected rows
        near_dup_threshold: Cosine similarity threshold for near-duplicates
        embedding_model: Sentence-transformers model name

    Returns:
        Statistics dictionary
    """
    # Read raw input
    raw_text = input_path.read_text(encoding="utf-8")

    # Strip markdown fences
    cleaned = strip_markdown_fences(raw_text)

    # Extract JSONL lines
    jsonl_lines = extract_jsonl_lines(cleaned)

    # Load existing data
    existing_questions, existing_qids, existing_question_texts, existing_stance_sigs = load_existing_data(all_path)

    # Track statistics
    stats = {
        "batch": batch_name,
        "total_lines": len(jsonl_lines),
        "parsed": 0,
        "valid": 0,
        "rejected": 0,
        "duplicate_qid": 0,
        "duplicate_question": 0,
        "duplicate_stances": 0,
        "near_duplicates": 0,
        "near_dup_details": [],
        "k_distribution": Counter(),
        "pattern_distribution": Counter(),
        "source_distribution": Counter(),
        "should_differ_count": 0,
        "total_pairs": 0,
    }

    # Prepare rejected file
    rejected_dir.mkdir(parents=True, exist_ok=True)
    rejected_path = rejected_dir / f"{batch_name}.jsonl"

    valid_rows = []

    with open(rejected_path, "w") as rej_f:
        for line_num, line in enumerate(jsonl_lines, 1):
            stats["parsed"] += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                stats["rejected"] += 1
                rej_f.write(json.dumps({
                    "line": line_num,
                    "raw": line,
                    "error": f"JSON decode error: {e}",
                }) + "\n")
                continue

            # Validate row
            result: ValidationResult = validate_row(row)

            if not result.valid:
                stats["rejected"] += 1
                rej_f.write(json.dumps({
                    "line": line_num,
                    "qid": row.get("qid", f"line_{line_num}"),
                    "errors": result.errors,
                    "warnings": result.warnings,
                }) + "\n")
                continue

            qid = row["qid"]

            # Check duplicate qid
            if qid in existing_qids:
                stats["rejected"] += 1
                stats["duplicate_qid"] += 1
                rej_f.write(json.dumps({
                    "line": line_num,
                    "qid": qid,
                    "errors": [f"Duplicate qid: {qid}"],
                    "warnings": [],
                }) + "\n")
                continue

            # Check duplicate question text
            q_text = row["question"].lower().strip()
            if q_text in existing_question_texts:
                stats["rejected"] += 1
                stats["duplicate_question"] += 1
                rej_f.write(json.dumps({
                    "line": line_num,
                    "qid": qid,
                    "errors": [f"Duplicate question text: {row['question'][:100]}"],
                    "warnings": [],
                }) + "\n")
                continue

            # Check duplicate stance list
            stance_sig = compute_stance_signature(row["stances"])
            if stance_sig in existing_stance_sigs:
                stats["rejected"] += 1
                stats["duplicate_stances"] += 1
                rej_f.write(json.dumps({
                    "line": line_num,
                    "qid": qid,
                    "errors": [f"Duplicate stance list: {row['stances']}"],
                    "warnings": [],
                }) + "\n")
                continue

            # Row is valid and not a duplicate
            valid_rows.append(row)
            stats["valid"] += 1

            # Update statistics
            stats["k_distribution"][len(row["stances"])] += 1
            stats["pattern_distribution"][row.get("pattern", "unknown")] += 1
            stats["source_distribution"][row.get("source", "unknown")] += 1

            for pair in row.get("order_pairs", []):
                stats["total_pairs"] += 1
                if pair.get("should_differ", False):
                    stats["should_differ_count"] += 1

    # Check near-duplicates against existing data
    if valid_rows and existing_questions:
        near_dups = flag_near_duplicates(
            valid_rows, existing_questions, embedding_model, near_dup_threshold
        )
        stats["near_duplicates"] = len(near_dups)
        stats["near_dup_details"] = [
            {"qid": qid, "matches": matches}
            for qid, matches in near_dups.items()
        ]

    # Append valid rows to all.jsonl
    if valid_rows:
        all_path.parent.mkdir(parents=True, exist_ok=True)
        with open(all_path, "a") as f:
            for row in valid_rows:
                f.write(json.dumps(row) + "\n")

    return stats


def print_stats(stats: dict[str, Any]):
    """Print ingestion statistics."""
    print(f"\n{'='*60}")
    print(f"Batch Ingestion Report: {stats['batch']}")
    print(f"{'='*60}")
    print(f"Total lines in input:     {stats['total_lines']}")
    print(f"Successfully parsed:      {stats['parsed']}")
    print(f"Valid (after validation): {stats['valid']}")
    print(f"Rejected:                 {stats['rejected']}")
    print(f"  - Duplicate qid:        {stats['duplicate_qid']}")
    print(f"  - Duplicate question:   {stats['duplicate_question']}")
    print(f"  - Duplicate stances:    {stats['duplicate_stances']}")
    print(f"  - Near-duplicates:      {stats['near_duplicates']}")
    print(f"\nK distribution:")
    for k in sorted(stats["k_distribution"]):
        print(f"  K={k}: {stats['k_distribution'][k]}")
    print(f"\nPattern distribution:")
    for p, c in stats["pattern_distribution"].most_common():
        print(f"  {p}: {c}")
    print(f"\nSource distribution:")
    for s, c in stats["source_distribution"].most_common():
        print(f"  {s}: {c}")
    print(f"\nOrder pairs:")
    print(f"  Total:                  {stats['total_pairs']}")
    print(f"  should_differ=True:     {stats['should_differ_count']}")
    if stats["total_pairs"] > 0:
        print(f"  should_differ=False:    {stats['total_pairs'] - stats['should_differ_count']}")
        print(f"  Differ ratio:           {stats['should_differ_count'] / stats['total_pairs']:.1%}")

    if stats["near_dup_details"]:
        print(f"\nNear-duplicate details:")
        for detail in stats["near_dup_details"]:
            print(f"  {detail['qid']}:")
            for match in detail["matches"]:
                print(f"    -> {match['existing_qid']} (sim={match['similarity']})")
                print(f"       '{match['existing_question'][:80]}...'")


def main():
    parser = argparse.ArgumentParser(
        description="Ingest a batch of LLM-generated data into data/all.jsonl",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest a batch file
  python scripts/ingest_batch.py data/raw/batch2_raw.txt --batch-name batch2

  # With custom paths
  python scripts/ingest_batch.py data/raw/batch2_raw.txt --batch-name batch2 --all-path data/all.jsonl --rejected-dir data/rejected
"""
    )
    parser.add_argument("input", type=Path, help="Path to raw LLM output file")
    parser.add_argument("--batch-name", type=str, required=True, help="Batch name (used for rejected file)")
    parser.add_argument("--all-path", type=Path, default=Path("data/all.jsonl"), help="Path to data/all.jsonl")
    parser.add_argument("--rejected-dir", type=Path, default=Path("data/rejected"), help="Directory for rejected rows")
    parser.add_argument("--near-dup-threshold", type=float, default=0.9, help="Cosine similarity threshold for near-duplicates")
    parser.add_argument("--embedding-model", type=str, default="all-MiniLM-L6-v2", help="Sentence-transformers model")

    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    stats = ingest_batch(
        args.input,
        args.batch_name,
        args.all_path,
        args.rejected_dir,
        args.near_dup_threshold,
        args.embedding_model,
    )

    print_stats(stats)


if __name__ == "__main__":
    main()
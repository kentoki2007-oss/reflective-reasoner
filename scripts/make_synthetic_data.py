#!/usr/bin/env python3
"""
Synthetic data generator for Reflective Reasoner.

This script provides:
1. A prompt builder for a strong LLM to generate questions, stances, arguments, and target distributions.
2. A validator that rejects rows with invalid data (probs don't sum to 1, indices out of range, etc.).
3. CLI to validate a JSONL file and print rejection statistics.

Does NOT call any API - just produces the prompt and validator.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# -----------------------------------------------------------------------------
# JSONL Schema Definition
# -----------------------------------------------------------------------------

# Pattern definitions for order-effect generation
PATTERNS = {
    "framing_first_last": (
        "A framing/context-setting argument (kind='support', target_stance=X) appears first vs. last. "
        "When first, it reframes how subsequent arguments are interpreted, changing the final stance. "
        "When last, it arrives too late to change the interpretation. should_differ=True for first-vs-last pairs."
    ),
    "primacy_anchor": (
        "The first argument (primacy anchor) sets a strong initial stance that subsequent arguments only weakly modify. "
        "Reordering changes which argument gets the primacy advantage. should_differ=True for different-first pairs."
    ),
    "commuting_opposed": (
        "Arguments are independent pieces of evidence (e.g., support stance A, support stance B). "
        "Order of independent considerations must not change the final distribution. "
        "ALL order_pairs MUST have should_differ=False. min_tv_gap=0."
    ),
    "pair_specific": (
        "Order effect exists only for a specific pair of arguments (e.g., A then B differs from B then A, "
        "but other reorderings don't matter). should_differ=True only for the specific interacting pair."
    ),
    "multi_framing": (
        "Multiple framing arguments at different positions. Only the first framing argument that appears "
        "captures the interpretation. should_differ=True when comparing sequences with different first framings."
    ),
    "neutral_noise": (
        "Arguments are mostly neutral or weak; order effects are small or absent. "
        "Mostly should_differ=False pairs, with at most one should_differ=True pair for a subtle framing."
    ),
}

VALID_PATTERNS = set(PATTERNS.keys())
VALID_SOURCES = {"hand", "llm", "human"}

SCHEMA_DESCRIPTION = """
JSONL Schema (one question per line):
{
  "qid": "str",                          # Unique question identifier
  "question": "str",                     # The question text
  "stances": ["str", ...],               # List of K stance descriptions (3 <= K <= 5)
  "prior": [float, ...],                 # Length-K probability vector, sums to 1
  "pattern": "str",                      # Order-effect pattern (see PATTERNS dict)
  "source": "str",                       # "hand" or "llm"
  "arguments": [                         # List of argument objects
    {
      "id": "str",                       # Unique argument identifier
      "text": "str",                     # Argument text
      "kind": "support|oppose|neutral",  # Argument type
      "target_stance": int|null,         # Index of target stance (0..K-1) or null for neutral
      "strength": float                  # Strength in [0, 1]
    },
    ...
  ],
  "sequences": [                         # List of argument orderings
    {
      "order": ["arg_id", ...],          # Ordered list of argument IDs
      "target_probs": [[float]*K, ...],  # Target stance probs after each step (length = len(order))
      "final_target": [float]*K,         # Final target distribution (same as last target_probs)
      "seq_idx": int                     # Sequence index within question
    },
    ...
  ],
  "order_pairs": [                       # Pairs of sequences to compare for order effects
    {
      "seq_a": int,                      # Index of sequence A
      "seq_b": int,                      # Index of sequence B
      "should_differ": bool,             # True if they should produce different outcomes
      "min_tv_gap": float                # Minimum TV distance required if should_differ=True
    },
    ...
  ]
}
"""


# -----------------------------------------------------------------------------
# Prompt Builder
# -----------------------------------------------------------------------------

def build_generation_prompt(
    num_questions: int = 5,
    min_stances: int = 3,
    max_stances: int = 5,
    min_arguments: int = 4,
    max_arguments: int = 8,
    min_sequences: int = 3,
    max_sequences: int = 4,
    topics: list[str] | None = None,
    pattern: str | None = None,
) -> str:
    """
    Build a prompt for a strong LLM to generate synthetic data.

    Args:
        num_questions: Number of questions to generate.
        min_stances: Minimum stances per question.
        max_stances: Maximum stances per question.
        min_arguments: Minimum arguments per question.
        max_arguments: Maximum arguments per question.
        min_sequences: Minimum sequences per question.
        max_sequences: Maximum sequences per question.
        topics: Optional list of topic areas to focus on.
        pattern: Optional pattern name from PATTERNS. If provided, includes pattern-specific instructions.

    Returns:
        Prompt string for the LLM.
    """
    if topics is None:
        topics = [
            "Existence and being",
            "Peace and conflict",
            "Love and relationships",
            "Grief and loss",
            "Death and mortality",
            "Innovation and progress",
        ]

    topic_str = ", ".join(topics)

    # Example row (from tests/test_make_synthetic_data.py:good_row())
    example_row = {
        "qid": "q1",
        "question": "What is peace?",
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
    import json
    example_json = json.dumps(example_row)

    pattern_section = ""
    if pattern:
        if pattern not in PATTERNS:
            raise ValueError(f"Unknown pattern: {pattern}. Valid: {sorted(VALID_PATTERNS)}")
        pattern_section = f"""
PATTERN: {pattern}
{PATTERNS[pattern]}
"""

    prompt = f"""You are an expert at creating structured reasoning datasets. Generate {num_questions} questions in the exact JSONL format specified below.

TOPICS: {topic_str}
{min_sequences}-{max_sequences} sequences per question

CONSTRAINTS:
- Each question has K stances where {min_stances} <= K <= {max_stances}
- Each question has {min_arguments}-{max_arguments} arguments
- Each question has {min_sequences}-{max_sequences} sequences (different orderings of arguments)
- Arguments have kind: "support", "oppose", or "neutral"
- Strength is a float in [0, 1]
- target_probs at each step must be a valid probability distribution (sums to 1, all >= 0)
- final_target must equal the last target_probs
- min_tv_gap is the minimum Total Variation distance required when should_differ=True
- Every question must have at least one order_pair with should_differ=True and at least one with should_differ=False
- Use a wide variety of topics across the generated questions; do not reuse the same topic
- "pattern" field must be one of: {sorted(VALID_PATTERNS)}
- "source" field must be "hand" or "llm"

{SCHEMA_DESCRIPTION}

EXAMPLE (valid, format only; write completely different content):
{example_json}

IMPORTANT RULES:
1. target_probs[t] represents the stance distribution AFTER processing order[t]
2. For "support" arguments: target probs should shift TOWARD target_stance
3. For "oppose" arguments: target probs should shift AWAY from target_stance
4. For "neutral" arguments: target probs should stay NEARLY THE SAME (small TV from previous)
5. All probabilities must sum to 1.0 exactly (within 1e-6)
6. All indices must be valid (0 <= target_stance < K, 0 <= seq_a,seq_b < num_sequences)
7. seq_a MUST NOT equal seq_b in any order_pair

ORDER-EFFECT RULE (apply consistently):
- should_differ=True ONLY when one argument reframes how the question should be read
  (a context-setting or reinterpreting argument) and another argument's force depends on that
  framing. Placing the framing argument first vs. last must change which stance wins.
- should_differ=False when the arguments are independent pieces of evidence or reasons;
  the order of independent considerations must not change the final distribution (TV <= 0.05).
- Both sequences in a pair must contain exactly the same arguments, only reordered.
- Roughly half of all order_pairs should be should_differ=False.
{pattern_section}

Generate {num_questions} diverse questions now. Output ONLY the JSONL lines, no explanations.
"""
    return prompt


# -----------------------------------------------------------------------------
# Validator
# -----------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """Result of validating a single JSONL row."""
    qid: str
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_row(row: dict[str, Any]) -> ValidationResult:
    """
    Validate a single row against the schema.

    Args:
        row: Parsed JSON object.

    Returns:
        ValidationResult with validity and any errors/warnings.
    """
    qid = row.get("qid", "unknown")
    errors = []
    warnings = []

    # Required fields (including new pattern and source)
    required = ["qid", "question", "stances", "prior", "pattern", "source", "arguments", "sequences", "order_pairs"]
    for field_name in required:
        if field_name not in row:
            errors.append(f"Missing required field: {field_name}")

    if errors:
        return ValidationResult(qid=qid, valid=False, errors=errors, warnings=warnings)

    # Pattern validation
    pattern = row.get("pattern")
    if pattern not in VALID_PATTERNS:
        errors.append(f"Invalid pattern '{pattern}'. Must be one of: {sorted(VALID_PATTERNS)}")

    # Source validation
    source = row.get("source")
    if source not in VALID_SOURCES:
        errors.append(f"Invalid source '{source}'. Must be one of: {sorted(VALID_SOURCES)}")

    # Stances
    stances = row["stances"]
    K = len(stances)
    if not (3 <= K <= 5):
        errors.append(f"K={K} stances, must be 3-5")

    # Check for separator character in stances (used for human rating forms)
    for i, stance in enumerate(stances):
        if "|" in stance:
            errors.append(f"Stance {i} contains '|' character, which is reserved as a separator: {stance!r}")

    # Prior
    prior = row["prior"]
    if len(prior) != K:
        errors.append(f"Prior length {len(prior)} != K={K}")
    else:
        prior_sum = sum(prior)
        if abs(prior_sum - 1.0) > 1e-6:
            errors.append(f"Prior sums to {prior_sum:.6f}, not 1.0")
        if any(p < 0 for p in prior):
            errors.append("Prior contains negative values")

    # Pattern-specific validation: commuting_opposed requires all should_differ=False
    if pattern == "commuting_opposed":
        for p_idx, pair in enumerate(row.get("order_pairs", [])):
            if pair.get("should_differ", False):
                errors.append(f"Order pair {p_idx}: pattern 'commuting_opposed' requires should_differ=False")

    # Arguments
    arg_ids = set()
    for i, arg in enumerate(row["arguments"]):
        # Required fields
        missing_fields = []
        for field_name in ["id", "text", "kind", "target_stance", "strength"]:
            if field_name not in arg:
                missing_fields.append(field_name)
                errors.append(f"Argument {i}: missing {field_name}")

        if missing_fields:
            continue  # Skip rest of validation for this argument

        # Unique ID
        if arg["id"] in arg_ids:
            errors.append(f"Duplicate argument ID: {arg['id']}")
        arg_ids.add(arg["id"])

        # Kind
        if arg["kind"] not in ("support", "oppose", "neutral"):
            errors.append(f"Argument {arg['id']}: invalid kind '{arg['kind']}'")

        # Target stance
        ts = arg["target_stance"]
        if arg["kind"] == "neutral":
            if ts is not None:
                warnings.append(f"Neutral argument {arg['id']} has target_stance={ts}, expected null")
        else:
            if ts is None:
                errors.append(f"Non-neutral argument {arg['id']} has null target_stance")
            elif not (0 <= ts < K):
                errors.append(f"Argument {arg['id']}: target_stance={ts} out of range [0, {K})")

        # Strength
        strength = arg["strength"]
        if not (0 <= strength <= 1):
            errors.append(f"Argument {arg['id']}: strength={strength} not in [0, 1]")

    # Sequences
    seq_order_ids = []
    for s_idx, seq in enumerate(row["sequences"]):
        missing_fields = []
        for field_name in ["order", "target_probs", "final_target", "seq_idx"]:
            if field_name not in seq:
                missing_fields.append(field_name)
                errors.append(f"Sequence {s_idx}: missing {field_name}")

        if missing_fields:
            seq_order_ids.append(None)  # Keep alignment with sequence indices
            continue  # Skip rest of validation for this sequence

        order = seq["order"]
        target_probs = seq["target_probs"]
        final_target = seq["final_target"]

        # Check all arg IDs in order exist
        for arg_id in order:
            if arg_id not in arg_ids:
                errors.append(f"Sequence {s_idx}: references unknown arg_id '{arg_id}'")

        # Length consistency
        if len(target_probs) != len(order):
            errors.append(f"Sequence {s_idx}: target_probs length {len(target_probs)} != order length {len(order)}")

        # Each target_probs is valid distribution
        for t, tp in enumerate(target_probs):
            if len(tp) != K:
                errors.append(f"Sequence {s_idx}, step {t}: target_probs length {len(tp)} != K={K}")
            else:
                tp_sum = sum(tp)
                if abs(tp_sum - 1.0) > 1e-6:
                    errors.append(f"Sequence {s_idx}, step {t}: probs sum to {tp_sum:.6f}")
                if any(p < -1e-6 for p in tp):
                    errors.append(f"Sequence {s_idx}, step {t}: negative probability")

        # Final target matches last target_probs
        if target_probs:
            last_tp = target_probs[-1]
            if len(last_tp) == K and len(final_target) == K:
                for k in range(K):
                    if abs(last_tp[k] - final_target[k]) > 1e-6:
                        errors.append(f"Sequence {s_idx}: final_target[{k}]={final_target[k]:.6f} != last target_probs[{k}]={last_tp[k]:.6f}")

        # Final target is valid distribution
        if len(final_target) != K:
            errors.append(f"Sequence {s_idx}: final_target length {len(final_target)} != K={K}")
        else:
            ft_sum = sum(final_target)
            if abs(ft_sum - 1.0) > 1e-6:
                errors.append(f"Sequence {s_idx}: final_target sums to {ft_sum:.6f}")
            if any(p < -1e-6 for p in final_target):
                errors.append(f"Sequence {s_idx}: final_target has negative probability")

        seq_order_ids.append(order)

    # Order pairs
    num_sequences = len(row["sequences"])
    for p_idx, pair in enumerate(row["order_pairs"]):
        missing_fields = []
        for field_name in ["seq_a", "seq_b", "should_differ", "min_tv_gap"]:
            if field_name not in pair:
                missing_fields.append(field_name)
                errors.append(f"Order pair {p_idx}: missing {field_name}")

        if missing_fields:
            continue  # Skip rest of validation for this order pair

        seq_a = pair["seq_a"]
        seq_b = pair["seq_b"]
        if seq_a == seq_b:
            errors.append(f"Order pair {p_idx}: seq_a and seq_b must be different (got {seq_a})")
        if not (0 <= seq_a < num_sequences):
            errors.append(f"Order pair {p_idx}: seq_a={seq_a} out of range [0, {num_sequences})")
        if not (0 <= seq_b < num_sequences):
            errors.append(f"Order pair {p_idx}: seq_b={seq_b} out of range [0, {num_sequences})")

        min_gap = pair["min_tv_gap"]
        if min_gap < 0 or min_gap > 1:
            errors.append(f"Order pair {p_idx}: min_tv_gap={min_gap} not in [0, 1]")

        # Check indices are valid and sequences have been validated (not None)
        if 0 <= seq_a < num_sequences and 0 <= seq_b < num_sequences \
                and seq_order_ids[seq_a] is not None and seq_order_ids[seq_b] is not None:
            oa = seq_order_ids[seq_a]
            ob = seq_order_ids[seq_b]

            # Check that sequences use the same argument sets
            if sorted(oa) != sorted(ob):
                errors.append(f"Order pair {p_idx}: sequences use different argument sets")

            # Identical order can't produce an order effect - this is a data bug
            if oa == ob and pair["should_differ"]:
                errors.append(f"Order pair {p_idx}: sequences have identical order but should_differ=True")

            # Check order pair labels agree with their own final_targets
            fa = row["sequences"][seq_a]["final_target"]
            fb = row["sequences"][seq_b]["final_target"]
            if len(fa) == K and len(fb) == K:
                tv = 0.5 * sum(abs(x - y) for x, y in zip(fa, fb))
                if pair["should_differ"] and tv < pair["min_tv_gap"] - 1e-6:
                    errors.append(f"Order pair {p_idx}: should_differ but final TV {tv:.3f} < min_tv_gap")
                if not pair["should_differ"] and tv > 0.05:
                    errors.append(f"Order pair {p_idx}: should not differ but final TV {tv:.3f} > 0.05")

    valid = len(errors) == 0
    return ValidationResult(qid=qid, valid=valid, errors=errors, warnings=warnings)


def validate_file(file_path: Path) -> dict[str, Any]:
    """
    Validate a JSONL file and return statistics.

    Args:
        file_path: Path to JSONL file.

    Returns:
        Dict with validation statistics.
    """
    total = 0
    valid = 0
    invalid = 0
    all_errors = []
    all_warnings = []
    qids_seen = set()

    with open(file_path, "r") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                invalid += 1
                all_errors.append(f"Line {line_num}: JSON decode error: {e}")
                continue

            # Check duplicate qid
            qid = row.get("qid", f"line_{line_num}")
            if qid in qids_seen:
                invalid += 1
                all_errors.append(f"Line {line_num}: Duplicate qid '{qid}'")
                continue
            qids_seen.add(qid)

            # Wrap validate_row in try/except to catch validator crashes
            try:
                result = validate_row(row)
            except Exception as e:
                invalid += 1
                all_errors.append(f"{qid}: validator crashed: {e}")
                continue

            if result.valid:
                valid += 1
            else:
                invalid += 1
                for err in result.errors:
                    all_errors.append(f"{qid}: {err}")
            for warn in result.warnings:
                all_warnings.append(f"{qid}: {warn}")

    return {
        "total": total,
        "valid": valid,
        "invalid": invalid,
        "validity_rate": valid / total if total > 0 else 0.0,
        "errors": all_errors,
        "warnings": all_warnings,
    }


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Synthetic data tools for Reflective Reasoner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
  # Generate prompt for LLM
  python scripts/make_synthetic_data.py prompt --num-questions 20 > prompt.txt

  # Validate a JSONL file
  python scripts/make_synthetic_data.py validate data/belief.jsonl

  # Validate with verbose output
  python scripts/make_synthetic_data.py validate data/belief.jsonl --verbose
"""
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Prompt command
    prompt_parser = subparsers.add_parser("prompt", help="Generate LLM prompt for data generation")
    prompt_parser.add_argument("--num-questions", type=int, default=10)
    prompt_parser.add_argument("--min-stances", type=int, default=3)
    prompt_parser.add_argument("--max-stances", type=int, default=5)
    prompt_parser.add_argument("--min-arguments", type=int, default=4)
    prompt_parser.add_argument("--max-arguments", type=int, default=8)
    prompt_parser.add_argument("--min-sequences", type=int, default=3)
    prompt_parser.add_argument("--max-sequences", type=int, default=4)
    prompt_parser.add_argument("--topics", nargs="+", help="Topic areas")
    prompt_parser.add_argument("--pattern", type=str, choices=sorted(VALID_PATTERNS), help="Order-effect pattern to focus on")

    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate a JSONL file")
    validate_parser.add_argument("file", type=Path, help="Path to JSONL file")
    validate_parser.add_argument("--verbose", "-v", action="store_true", help="Print all errors/warnings")

    args = parser.parse_args()

    if args.command == "prompt":
        prompt = build_generation_prompt(
            num_questions=args.num_questions,
            min_stances=args.min_stances,
            max_stances=args.max_stances,
            min_arguments=args.min_arguments,
            max_arguments=args.max_arguments,
            min_sequences=args.min_sequences,
            max_sequences=args.max_sequences,
            topics=args.topics,
            pattern=args.pattern,
        )
        print(prompt)

    elif args.command == "validate":
        if not args.file.exists():
            print(f"Error: File not found: {args.file}", file=sys.stderr)
            sys.exit(1)

        results = validate_file(args.file)

        print(f"\nValidation Results for {args.file}")
        print("=" * 50)
        print(f"Total rows:     {results['total']}")
        print(f"Valid:          {results['valid']}")
        print(f"Invalid:        {results['invalid']}")
        print(f"Validity rate:  {results['validity_rate']:.1%}")

        if results['errors']:
            print(f"\nErrors ({len(results['errors'])}):")
            if args.verbose:
                for err in results['errors']:
                    print(f"  - {err}")
            else:
                # Show first 10
                for err in results['errors'][:10]:
                    print(f"  - {err}")
                if len(results['errors']) > 10:
                    print(f"  ... and {len(results['errors']) - 10} more (use --verbose)")

        if results['warnings']:
            print(f"\nWarnings ({len(results['warnings'])}):")
            if args.verbose:
                for warn in results['warnings']:
                    print(f"  - {warn}")
            else:
                for warn in results['warnings'][:10]:
                    print(f"  - {warn}")
                if len(results['warnings']) > 10:
                    print(f"  ... and {len(results['warnings']) - 10} more (use --verbose)")

        # Exit code
        if results['invalid'] > 0:
            sys.exit(1)
        else:
            sys.exit(0)


if __name__ == "__main__":
    main()
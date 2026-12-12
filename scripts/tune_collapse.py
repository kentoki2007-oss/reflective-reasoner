#!/usr/bin/env python3
"""
Tune collapse threshold on validation split.

This script sweeps conflict thresholds on the validation set and writes
the best threshold to a JSON file for use in final evaluation.

Usage:
    python scripts/tune_collapse.py --val-data data/val.jsonl --output config/collapse_threshold.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from belief.encoder import ArgumentEncoder
from belief.losses import TrainConfig
from belief.state import init_state, stance_probs
from belief.collapse import CollapseRule
from eval.harness import (
    BeliefWithCollapse,
    FakeLM,
    classify_stance,
    commit_vs_hedge_test,
    run_evaluation_suite,
)


def load_val_questions(val_path: str) -> list[dict]:
    """Load validation questions from JSONL."""
    import jsonlines
    questions = []
    with jsonlines.open(val_path) as reader:
        for obj in reader:
            questions.append(obj)
    return questions


def evaluate_threshold(
    encoder: ArgumentEncoder,
    config: TrainConfig,
    val_questions: list[dict],
    threshold: float,
    device: str = "cpu",
) -> dict:
    """Evaluate a single threshold on validation questions."""
    # Create system with this threshold
    fake_lm = FakeLM(seed=42)

    def gen_fn(prompt):
        return fake_lm.generate(prompt)

    def cls_fn(text, labels):
        return classify_stance(text, labels, fake_lm.logprobs)

    # Use a simple commit vs hedge test on val questions
    # We'll measure how well the system commits when it should and avoids committing when it shouldn't
    commit_rates = []
    for q in val_questions:
        stances = q.get("stances", ["A", "B", "C"])
        prior = q.get("prior", [1.0/len(stances)] * len(stances))

        system = BeliefWithCollapse(
            encoder, config, gen_fn, cls_fn,
            collapse_threshold=threshold,
            device=device,
            trigger="conflict",
            post_collapse="soft",
        )

        # Feed a sequence of strong supporting arguments for the first stance
        # This should trigger collapse if threshold is appropriate
        args = [
            {"text": f"Strong argument for {stances[0]} {i}", "kind": "support", "target_stance": 0, "strength": 0.8}
            for i in range(5)
        ]

        result = commit_vs_hedge_test(system, q, args, n_trials=3)
        commit_rates.append(result.metrics["commit_rate"])

    return {
        "threshold": threshold,
        "mean_commit_rate": float(np.mean(commit_rates)),
        "std_commit_rate": float(np.std(commit_rates)),
    }


def main():
    parser = argparse.ArgumentParser(description="Tune collapse threshold on validation split")
    parser.add_argument("--val-data", type=str, required=True, help="Path to validation JSONL file")
    parser.add_argument("--output", type=str, required=True, help="Output JSON file for best threshold")
    parser.add_argument("--encoder-path", type=str, help="Path to trained encoder checkpoint (optional)")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run on")
    parser.add_argument("--min-threshold", type=float, default=0.1, help="Minimum threshold to test")
    parser.add_argument("--max-threshold", type=float, default=0.8, help="Maximum threshold to test")
    parser.add_argument("--num-thresholds", type=int, default=15, help="Number of thresholds to test")
    args = parser.parse_args()

    val_path = Path(args.val_data)
    if not val_path.exists():
        raise FileNotFoundError(f"Validation data not found: {val_path}")

    # Load validation questions
    val_questions = load_val_questions(val_path)
    print(f"Loaded {len(val_questions)} validation questions")

    # Initialize encoder
    if args.encoder_path and Path(args.encoder_path).exists():
        from belief.checkpoint import load_encoder_only
        encoder = load_encoder_only(args.encoder_path, device=args.device)
        print(f"Loaded encoder from {args.encoder_path}")
    else:
        # Use untrained encoder with default config
        encoder = ArgumentEncoder(embed_dim=384, K_max=5, hidden=256)
        print("Using untrained encoder (random weights)")

    config = TrainConfig()

    # Sweep thresholds
    K = encoder.K_max
    max_conflict = 1.0 - 1.0 / K
    max_threshold = min(args.max_threshold, max_conflict)

    thresholds = np.linspace(args.min_threshold, max_threshold, args.num_thresholds)
    results = []

    print(f"Sweeping thresholds from {thresholds[0]:.3f} to {thresholds[-1]:.3f} (max conflict for K={K} is {max_conflict:.3f})")

    for threshold in thresholds:
        print(f"  Testing threshold={threshold:.3f}...", end=" ", flush=True)
        try:
            result = evaluate_threshold(encoder, config, val_questions, float(threshold), args.device)
            results.append(result)
            print(f"commit_rate={result['mean_commit_rate']:.3f}")
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                "threshold": float(threshold),
                "mean_commit_rate": 0.0,
                "std_commit_rate": 0.0,
                "error": str(e),
            })

    # Select best threshold: we want a balance - not too eager (high commit rate on neutral),
    # not too reluctant (low commit rate on strong evidence).
    # For now, pick threshold that gives ~50% commit rate on strong evidence
    valid_results = [r for r in results if "error" not in r]
    if valid_results:
        # Target ~0.5 commit rate for strong arguments
        target_rate = 0.5
        best = min(valid_results, key=lambda r: abs(r["mean_commit_rate"] - target_rate))
        best_threshold = best["threshold"]
        print(f"\nBest threshold: {best_threshold:.3f} (commit_rate={best['mean_commit_rate']:.3f})")
    else:
        best_threshold = 0.45
        print(f"\nNo valid results, using default: {best_threshold}")

    # Write output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "best_threshold": best_threshold,
            "max_conflict": max_conflict,
            "K": K,
            "all_results": results,
        }, f, indent=2)
    print(f"Results written to {output_path}")


if __name__ == "__main__":
    main()
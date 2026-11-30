#!/usr/bin/env python3
"""
Final evaluation on the held-out test split.

This script evaluates a frozen model configuration on the test split EXACTLY ONCE.
The test split is NEVER used for hyperparameter selection, checkpoint selection,
or any other form of model selection.

Usage:
    python scripts/final_eval.py --model-path runs/exp1/best_model.pt --splits data/splits.json --data data/all.jsonl --out results/final_test.json

    # With optional baseline comparison
    python scripts/final_eval.py --model-path runs/exp1/best_model.pt --splits data/splits.json --data data/all.jsonl --out results/final_test.json --baseline-model-path runs/exp1_baseline/best_model.pt

    # Force overwrite existing output
    python scripts/final_eval.py --model-path runs/exp1/best_model.pt --splits data/splits.json --data data/all.jsonl --out results/final_test.json --force
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

# Add parent directory to path for belief module
sys.path.insert(0, str(Path(__file__).parent.parent))

from belief.checkpoint import load_encoder
from belief.encoder import ArgumentEncoder
from belief.losses import TrainConfig
from belief.state import init_state, stance_probs, apply_measurement
from belief.train import (
    BeliefDataset,
    collate_fn,
    evaluate,
    evaluate_order_pairs,
    CommutativeEncoder,
)


def load_questions(data_path: Path) -> list[dict[str, Any]]:
    """Load all questions from JSONL file."""
    questions = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def load_splits(splits_path: Path) -> dict[str, Any]:
    """Load splits from JSON file."""
    with open(splits_path, "r", encoding="utf-8") as f:
        return json.load(f)


def filter_questions(questions: list[dict], qids: set[str]) -> list[dict]:
    """Filter questions by qid."""
    return [q for q in questions if q["qid"] in qids]


def write_jsonl(questions: list[dict], path: Path):
    """Write questions to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")


def evaluate_on_questions(
    encoder: torch.nn.Module,
    questions: list[dict],
    config: TrainConfig,
    device: str = "cpu",
) -> dict[str, float]:
    """Evaluate encoder on a list of questions."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        data_path = tmp_path / "eval.jsonl"
        write_jsonl(questions, data_path)

        dataset = BeliefDataset(
            str(data_path), encoder, K_max=5, split="train",
            val_ratio=0.0, seed=config.seed, device=device,
            init_coherence=config.init_coherence, pair_mode=False
        )
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)

        # Create pair dataset for order pair evaluation
        pair_dataset = BeliefDataset(
            str(data_path), encoder, K_max=5, split="train",
            val_ratio=0.0, seed=config.seed, device=device,
            init_coherence=config.init_coherence, pair_mode=True
        )
        pair_loader = DataLoader(pair_dataset, batch_size=config.batch_size, shuffle=False,
                                 collate_fn=collate_fn, num_workers=0) if len(pair_dataset) > 0 else None

        metrics = evaluate(encoder, loader, config, pair_loader)

    # Extract key metrics
    result = {
        "final_kl_floored": metrics.get("val_final_kl_floored", 0.0),
        "final_kl_raw": metrics.get("val_final_kl_raw", 0.0),
        "mean_kl_floored": metrics.get("val_mean_kl_floored", 0.0),
        "mean_kl_raw": metrics.get("val_mean_kl_raw", 0.0),
        "argmax_acc": metrics.get("val_argmax_acc", 0.0),
        "neutral_tv": metrics.get("val_neutral_tv", 0.0),
        "mean_vn_entropy": metrics.get("val_mean_vn_entropy", 0.0),
        "mean_shannon_entropy": metrics.get("val_mean_shannon_entropy", 0.0),
        "mean_norm_shannon_entropy": metrics.get("val_mean_norm_shannon_entropy", 0.0),
        "mean_purity": metrics.get("val_mean_purity", 0.0),
        "mean_coherence_l1": metrics.get("val_mean_coherence_l1", 0.0),
        "mean_strength": metrics.get("val_mean_strength", 0.0),
        "mean_born": metrics.get("val_mean_born", 0.0),
        "order_gap": metrics.get("val_order_gap", 0.0),
        "order_leak": metrics.get("val_order_leak", 0.0),
    }
    return result


def compute_do_nothing_baseline(questions: list[dict]) -> dict[str, float]:
    """Compute 'predict the prior' baseline metrics."""
    kls = []
    for q in questions:
        prior = np.array(q["prior"])
        for seq in q.get("sequences", []):
            final_target = np.array(seq["final_target"])
            # Pad prior to match final_target length if needed
            if len(prior) < len(final_target):
                prior_padded = np.pad(prior, (0, len(final_target) - len(prior)), constant_values=0.0)
            else:
                prior_padded = prior[:len(final_target)]
            kl = np.sum(final_target * np.log((final_target + 1e-8) / (prior_padded + 1e-8)))
            kls.append(kl)

    return {
        "final_kl_floored": float(np.mean(kls)) if kls else 0.0,
        "final_kl_raw": float(np.mean(kls)) if kls else 0.0,
        "mean_kl_floored": float(np.mean(kls)) if kls else 0.0,
        "mean_kl_raw": float(np.mean(kls)) if kls else 0.0,
        "argmax_acc": float("nan"),
        "neutral_tv": float("nan"),
        "mean_vn_entropy": float("nan"),
        "mean_shannon_entropy": float("nan"),
        "mean_norm_shannon_entropy": float("nan"),
        "mean_purity": float("nan"),
        "mean_coherence_l1": float("nan"),
        "mean_strength": float("nan"),
        "mean_born": float("nan"),
        "order_gap": float("nan"),
        "order_leak": float("nan"),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Final evaluation on test split",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate a single model checkpoint on test split
  python scripts/final_eval.py --model-path runs/exp1/best_model.pt \
    --splits data/splits.json --data data/all.jsonl --out results/final_test.json

  # With optional baseline comparison
  python scripts/final_eval.py --model-path runs/exp1/best_model.pt \
    --splits data/splits.json --data data/all.jsonl --out results/final_test.json \
    --baseline-model-path runs/exp1_baseline/best_model.pt

  # Force overwrite existing output
  python scripts/final_eval.py --model-path runs/exp1/best_model.pt \
    --splits data/splits.json --data data/all.jsonl --out results/final_test.json --force
"""
    )
    parser.add_argument("--model-path", type=Path, required=True,
                        help="Path to model checkpoint (.pt file)")
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"),
                        help="Path to splits.json")
    parser.add_argument("--data", type=Path, default=Path("data/all.jsonl"),
                        help="Path to data/all.jsonl")
    parser.add_argument("--out", type=Path, default=Path("results/final_test.json"),
                        help="Output path for results")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing output file")
    parser.add_argument("--baseline-model-path", type=Path, default=None,
                        help="Optional path to commutative baseline checkpoint for comparison")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device (cpu or cuda)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size for evaluation")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--allow-unverified", action="store_true",
                        help="Bypass data leakage check for experimental checkpoints")

    args = parser.parse_args()

    # Validate inputs
    if not args.model_path.exists():
        print(f"Error: Model checkpoint not found: {args.model_path}", file=sys.stderr)
        sys.exit(1)
    if not args.splits.exists():
        print(f"Error: Splits file not found: {args.splits}", file=sys.stderr)
        sys.exit(1)
    if not args.data.exists():
        print(f"Error: Data file not found: {args.data}", file=sys.stderr)
        sys.exit(1)
    if args.out.exists() and not args.force:
        print(f"Error: Output file already exists: {args.out}", file=sys.stderr)
        print("Use --force to overwrite.", file=sys.stderr)
        sys.exit(1)
    if args.baseline_model_path and not args.baseline_model_path.exists():
        print(f"Error: Baseline model checkpoint not found: {args.baseline_model_path}", file=sys.stderr)
        sys.exit(1)

    # Load data and splits
    print(f"Loading data from {args.data}")
    questions = load_questions(args.data)
    print(f"Loaded {len(questions)} questions")

    print(f"Loading splits from {args.splits}")
    splits = load_splits(args.splits)
    test_qids = set(splits.get("test", []))
    train_qids = set(splits.get("train", []))
    val_qids = set(splits.get("val", []))
    print(f"Test split has {len(test_qids)} questions")
    print(f"Train split has {len(train_qids)} questions")
    print(f"Val split has {len(val_qids)} questions")

    # Filter test questions
    test_questions = filter_questions(questions, test_qids)
    if not test_questions:
        print("Error: No test questions found!", file=sys.stderr)
        sys.exit(1)
    print(f"Filtered to {len(test_questions)} test questions")

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load main model using load_encoder (gets config from checkpoint)
    print(f"Loading model from {args.model_path}")
    encoder, checkpoint_config, checkpoint = load_encoder(args.model_path, device=args.device)

    # Check for train/test and val/test overlap
    checkpoint_train_qids = set(checkpoint.get("train_qids", []))
    checkpoint_val_qids = set(checkpoint.get("val_qids", []))

    # Check for empty train_qids or val_qids in checkpoint
    unverified = False
    if not checkpoint_train_qids:
        if args.allow_unverified:
            print("WARNING: Checkpoint has empty train_qids. Marking output as UNVERIFIED.")
            unverified = True
        else:
            print("ERROR: Checkpoint has empty train_qids. Aborting.", file=sys.stderr)
            print("This checkpoint may not have been properly trained.", file=sys.stderr)
            sys.exit(1)
    if not checkpoint_val_qids:
        if args.allow_unverified:
            print("WARNING: Checkpoint has empty val_qids. Marking output as UNVERIFIED.")
            unverified = True
        else:
            print("ERROR: Checkpoint has empty val_qids. Aborting.", file=sys.stderr)
            print("This checkpoint may not have been properly trained.", file=sys.stderr)
            sys.exit(1)

    overlap_train_test = checkpoint_train_qids & test_qids
    overlap_val_test = checkpoint_val_qids & test_qids

    if overlap_train_test:
        if args.allow_unverified:
            print(f"WARNING: Test split overlaps with training questions from checkpoint: {overlap_train_test}")
            print("Continuing anyway due to --allow-unverified flag.")
            unverified = True
        else:
            print(f"ERROR: Test split overlaps with training questions from checkpoint: {overlap_train_test}", file=sys.stderr)
            print("This indicates data leakage. Aborting.", file=sys.stderr)
            sys.exit(1)
    if overlap_val_test:
        if args.allow_unverified:
            print(f"WARNING: Test split overlaps with validation questions from checkpoint: {overlap_val_test}")
            print("Continuing anyway due to --allow-unverified flag.")
            unverified = True
        else:
            print(f"ERROR: Test split overlaps with validation questions from checkpoint: {overlap_val_test}", file=sys.stderr)
            print("This indicates data leakage. Aborting.", file=sys.stderr)
            sys.exit(1)

    if not args.allow_unverified and not unverified:
        print("Data leakage check passed: test split is disjoint from checkpoint train/val splits.")
    else:
        print("Data leakage check skipped or warnings issued (--allow-unverified flag set or empty qids).")

    # Extract encoder config from checkpoint
    enc_config = checkpoint.get("encoder_config", {})
    checkpoint_mode = enc_config.get("mode", "soft_projector")
    checkpoint_strength_init = enc_config.get("strength_init", 0.05)
    checkpoint_init_coherence = checkpoint.get("config", {}).get("init_coherence", 0.0)
    checkpoint_embed_dim = enc_config.get("embed_dim", 384)
    checkpoint_K_max = enc_config.get("K_max", 5)
    checkpoint_use_attention = enc_config.get("use_attention", False)

    print(f"Checkpoint encoder config:")
    print(f"  mode: {checkpoint_mode}")
    print(f"  strength_init: {checkpoint_strength_init}")
    print(f"  init_coherence: {checkpoint_init_coherence}")
    print(f"  embed_dim: {checkpoint_embed_dim}")
    print(f"  K_max: {checkpoint_K_max}")
    print(f"  use_attention: {checkpoint_use_attention}")

    # Verify encoder matches checkpoint config
    if encoder.mode != checkpoint_mode:
        print(f"WARNING: Encoder mode mismatch: encoder={encoder.mode}, checkpoint={checkpoint_mode}")
    if abs(encoder.strength_init - checkpoint_strength_init) > 1e-6:
        print(f"WARNING: Encoder strength_init mismatch: encoder={encoder.strength_init}, checkpoint={checkpoint_strength_init}")

    # Create evaluation config from checkpoint config
    eval_config = TrainConfig(
        epochs=1,  # Not used for eval
        batch_size=args.batch_size,
        lr=0.0,
        seed=args.seed,
        device=args.device,
        checkpoint_dir="",
        wandb=False,
        run_baseline=False,
        patience=0,
        fair_comparison=True,
        pair_every_n_steps=1,
        strength_cap=0.99,
        log_every=1,
        verbose=False,
        strength_init=checkpoint_strength_init,
        init_coherence=checkpoint_init_coherence,
        step_loss_weight=1.0,
        final_loss_weight=2.0,
        neutral_loss_weight=1.0,
        order_loss_weight=1.0,
        strength_reg_weight=1.0,
        validity_loss_weight=0.1,
        born_floor_weight=0.5,
        born_floor=0.05,
    )

    # Evaluate main model
    print("\nEvaluating main model on test split...")
    main_metrics = evaluate_on_questions(encoder, test_questions, eval_config, args.device)

    # Evaluate baseline model if provided
    baseline_metrics = None
    if args.baseline_model_path:
        print(f"\nLoading baseline model from {args.baseline_model_path}")
        baseline_encoder, baseline_checkpoint_config, baseline_checkpoint = load_encoder(args.baseline_model_path, device=args.device)

        # Check baseline for data leakage too
        baseline_train_qids = set(baseline_checkpoint.get("train_qids", []))
        baseline_val_qids = set(baseline_checkpoint.get("val_qids", []))

        overlap_train_test_baseline = baseline_train_qids & test_qids
        overlap_val_test_baseline = baseline_val_qids & test_qids

        if overlap_train_test_baseline:
            if args.allow_unverified:
                print(f"WARNING: Test split overlaps with baseline training questions: {overlap_train_test_baseline}")
                print("Continuing anyway due to --allow-unverified flag.")
            else:
                print(f"ERROR: Test split overlaps with baseline training questions: {overlap_train_test_baseline}", file=sys.stderr)
                sys.exit(1)
        if overlap_val_test_baseline:
            if args.allow_unverified:
                print(f"WARNING: Test split overlaps with baseline validation questions: {overlap_val_test_baseline}")
                print("Continuing anyway due to --allow-unverified flag.")
            else:
                print(f"ERROR: Test split overlaps with baseline validation questions: {overlap_val_test_baseline}", file=sys.stderr)
                sys.exit(1)

        if not args.allow_unverified:
            print("Baseline data leakage check passed.")
        else:
            print("Baseline data leakage check skipped (--allow-unverified flag set).")
        print(f"\nEvaluating baseline model on test split...")
        baseline_metrics = evaluate_on_questions(baseline_encoder, test_questions, eval_config, args.device)

    # Compute do-nothing baseline
    print("\nComputing do-nothing baseline (predict prior)...")
    do_nothing_metrics = compute_do_nothing_baseline(test_questions)

    # Prepare results
    results = {
        "model_path": str(args.model_path),
        "splits_path": str(args.splits),
        "data_path": str(args.data),
        "unverified": unverified,
        "checkpoint_config": {
            "mode": checkpoint_mode,
            "strength_init": checkpoint_strength_init,
            "init_coherence": checkpoint_init_coherence,
            "embed_dim": checkpoint_embed_dim,
            "K_max": checkpoint_K_max,
            "use_attention": checkpoint_use_attention,
        },
        "test_metrics": {
            "quantum": main_metrics,
            "baseline": baseline_metrics,
            "do_nothing": do_nothing_metrics,
        },
        "n_test_questions": len(test_questions),
        "test_qids": list(test_qids),
        "data_leakage_check": {
            "train_test_overlap": list(overlap_train_test),
            "val_test_overlap": list(overlap_val_test),
            "passed": len(overlap_train_test) == 0 and len(overlap_val_test) == 0,
        },
    }

    if baseline_metrics:
        results["test_metrics"]["comparison"] = {
            "quantum_vs_baseline_kl_diff": main_metrics["final_kl_floored"] - baseline_metrics["final_kl_floored"],
            "quantum_vs_do_nothing_kl_diff": main_metrics["final_kl_floored"] - do_nothing_metrics["final_kl_floored"],
            "baseline_vs_do_nothing_kl_diff": baseline_metrics["final_kl_floored"] - do_nothing_metrics["final_kl_floored"],
        }

    # Save results
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print("FINAL TEST RESULTS")
    print(f"{'='*60}")
    print(f"Test questions: {len(test_questions)}")
    print(f"Test QIDs: {list(test_qids)}")
    if unverified:
        print("UNVERIFIED: checkpoint had empty train_qids or val_qids, or --allow-unverified was used.")
    print(f"\n{'Metric':<30} {'Quantum':>12} {'Baseline':>12} {'Do-Nothing':>12}")
    print(f"{'-'*30} {'-'*12} {'-'*12} {'-'*12}")
    metrics_to_show = [
        ("Final KL (floored)", "final_kl_floored", True),
        ("Final KL (raw)", "final_kl_raw", True),
        ("Argmax Acc", "argmax_acc", False),
        ("Order Gap", "order_gap", False),
        ("Order Leak", "order_leak", True),
        ("Mean Strength", "mean_strength", False),
        ("Mean Purity", "mean_purity", True),
        ("Mean Shannon Entropy", "mean_shannon_entropy", False),
    ]
    for name, key, lower_better in metrics_to_show:
        q_val = main_metrics[key]
        b_val = baseline_metrics[key] if baseline_metrics else float("nan")
        d_val = do_nothing_metrics[key]
        print(f"{name:<30} {q_val:>12.4f} {b_val:>12.4f} {d_val:>12.4f}")

    if baseline_metrics:
        kl_diff = main_metrics["final_kl_floored"] - baseline_metrics["final_kl_floored"]
        print(f"\nQuantum - Baseline KL difference: {kl_diff:+.4f}")
        if kl_diff < 0:
            print("-> Quantum model BEATS baseline on final KL!")
        else:
            print("-> Quantum model does NOT beat baseline on final KL (valid finding)")

    print(f"\nSaved results to {args.out}")

    print("\nREMINDER: This test evaluation should be run EXACTLY ONCE.")
    print("The test split must NEVER be used for model selection.")


if __name__ == "__main__":
    main()
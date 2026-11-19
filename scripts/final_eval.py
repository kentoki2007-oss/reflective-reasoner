#!/usr/bin/env python3
"""
Final evaluation on the held-out test split.

This script evaluates a frozen model configuration on the test split EXACTLY ONCE.
The test split is NEVER used for hyperparameter selection, checkpoint selection,
or any other form of model selection.

Usage:
    python scripts/final_eval.py --model-path results/quantum_fold0_seed0/best.pt --splits data/splits.json --data data/all.jsonl --out results/final_test.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

# Add parent directory to path for belief module
sys.path.insert(0, str(Path(__file__).parent.parent))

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
    with open(data_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def load_splits(splits_path: Path) -> dict[str, Any]:
    """Load splits from JSON file."""
    with open(splits_path, "r") as f:
        return json.load(f)


def filter_questions(questions: list[dict], qids: set[str]) -> list[dict]:
    """Filter questions by qid."""
    return [q for q in questions if q["qid"] in qids]


def write_jsonl(questions: list[dict], path: Path):
    """Write questions to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")


def load_model(model_path: Path, mode: str, strength_init: float, init_coherence: float,
               embed_dim: int = 384, K_max: int = 5, device: str = "cpu"):
    """Load a trained model from checkpoint."""
    if mode == "commutative":
        encoder = CommutativeEncoder(embed_dim, K_max).to(device)
    else:
        encoder = ArgumentEncoder(
            embed_dim=embed_dim,
            K_max=K_max,
            mode=mode,
            strength_init=strength_init,
        ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    encoder.eval()
    return encoder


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


def main():
    parser = argparse.ArgumentParser(
        description="Final evaluation on test split",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate a single model checkpoint on test split
  python scripts/final_eval.py --model-path results/quantum_fold0_seed0/best.pt \
    --splits data/splits.json --data data/all.jsonl --out results/final_test.json

  # With custom config
  python scripts/final_eval.py --model-path results/quantum/best.pt \
    --splits data/splits.json --data data/all.jsonl \
    --mode soft_projector --strength-init 0.5 --init-coherence 1.0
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
    parser.add_argument("--mode", type=str, default="soft_projector",
                        choices=["soft_projector", "full_psd", "commutative"],
                        help="Encoder mode")
    parser.add_argument("--strength-init", type=float, default=0.5,
                        help="Initial strength value")
    parser.add_argument("--init-coherence", type=float, default=1.0,
                        help="Initial coherence value")
    parser.add_argument("--embed-dim", type=int, default=384,
                        help="Embedding dimension")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device (cpu or cuda)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size for evaluation")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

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

    # Load data and splits
    print(f"Loading data from {args.data}")
    questions = load_questions(args.data)
    print(f"Loaded {len(questions)} questions")

    print(f"Loading splits from {args.splits}")
    splits = load_splits(args.splits)
    test_qids = set(splits.get("test", []))
    print(f"Test split has {len(test_qids)} questions")

    # Filter test questions
    test_questions = filter_questions(questions, test_qids)
    if not test_questions:
        print("Error: No test questions found!", file=sys.stderr)
        sys.exit(1)
    print(f"Filtered to {len(test_questions)} test questions")

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load model
    print(f"Loading model from {args.model_path}")
    encoder = load_model(
        args.model_path,
        args.mode,
        args.strength_init,
        args.init_coherence,
        args.embed_dim,
        device=args.device,
    )

    # Create evaluation config
    config = TrainConfig(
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
        strength_init=args.strength_init,
        init_coherence=args.init_coherence,
        step_loss_weight=1.0,
        final_loss_weight=2.0,
        neutral_loss_weight=1.0,
        order_loss_weight=1.0,
        strength_reg_weight=1.0,
        validity_loss_weight=0.1,
        born_floor_weight=0.5,
        born_floor=0.05,
    )

    # Evaluate
    print("Evaluating on test split...")
    metrics = evaluate_on_questions(encoder, test_questions, config, args.device)

    # Prepare results
    results = {
        "model_path": str(args.model_path),
        "splits_path": str(args.splits),
        "data_path": str(args.data),
        "config": {
            "mode": args.mode,
            "strength_init": args.strength_init,
            "init_coherence": args.init_coherence,
            "embed_dim": args.embed_dim,
            "device": args.device,
            "batch_size": args.batch_size,
            "seed": args.seed,
        },
        "test_metrics": metrics,
        "n_test_questions": len(test_questions),
        "test_qids": list(test_qids),
    }

    # Save results
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nFinal Test Results:")
    print(f"  Final KL (floored):     {metrics['final_kl_floored']:.4f}")
    print(f"  Final KL (raw):         {metrics['final_kl_raw']:.4f}")
    print(f"  Argmax Accuracy:        {metrics['argmax_acc']:.4f}")
    print(f"  Order Gap:              {metrics['order_gap']:.4f}")
    print(f"  Order Leak:             {metrics['order_leak']:.4f}")
    print(f"  Mean Strength:          {metrics['mean_strength']:.4f}")
    print(f"  Mean Purity:            {metrics['mean_purity']:.4f}")
    print(f"  Mean Shannon Entropy:   {metrics['mean_shannon_entropy']:.4f}")
    print(f"\nSaved results to {args.out}")

    print("\n⚠️  REMINDER: This test evaluation should be run EXACTLY ONCE.")
    print("    The test split must NEVER be used for model selection.")


if __name__ == "__main__":
    main()
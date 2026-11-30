#!/usr/bin/env python3
"""
Generalization test for Reflective Reasoner.

Runs cross-validation experiments comparing quantum model variants and commutative baseline.
All variants train through the SAME belief.train.train() path for fair comparison.

Usage:
    python scripts/run_experiment.py --data data/batch1.jsonl --cv loo --epochs 150 --lr 3e-3 --seeds 3 --no-early-stop
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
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
    collate_pair_fn,
    unroll_sequence,
    unroll_sequence_pair,
    evaluate,
    evaluate_order_pairs,
    compute_losses,
    compute_losses_pair,
    train,
    CommutativeEncoder,
)


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """Configuration for the experiment."""
    data_path: str
    splits_path: str | None = None  # Path to splits.json for fixed train/val/test
    seeds: int = 3
    epochs: int = 150
    cv: str = "loo"  # "split" or "loo"
    val_ratio: float = 0.2
    batch_size: int = 16
    lr: float = 3e-3
    device: str = "cpu"
    strength_cap: float = 0.9
    patience: int = 0  # 0 = off
    log_every: int = 10
    verbose: bool = False
    out_dir: str = "results"
    no_early_stop: bool = True  # Default ON for fair comparison
    metric_source: str = "expressed"  # "expressed" (stance_probs) or "internal" (belief_probs)


# -----------------------------------------------------------------------------
# Variant definitions
# -----------------------------------------------------------------------------

@dataclass
class VariantConfig:
    """Configuration for a single model variant."""
    name: str
    mode: str  # "soft_projector" or "commutative"
    strength_init: float
    init_coherence: float


VARIANTS = [
    VariantConfig("quantum", "soft_projector", 0.5, 1.0),
    VariantConfig("commutative", "commutative", 0.05, 0.0),
    VariantConfig("ablation_low_strength", "soft_projector", 0.05, 0.0),
    VariantConfig("ablation_no_coherence", "soft_projector", 0.5, 0.0),
]


# -----------------------------------------------------------------------------
# Data loading and splitting
# -----------------------------------------------------------------------------

def load_questions(data_path: str) -> list[dict[str, Any]]:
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


def split_questions(questions: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Split questions into train/val by question ID."""
    np.random.seed(seed)
    qids = [q["qid"] for q in questions]
    qid_to_question = {q["qid"]: q for q in questions}

    n_val = max(1, int(len(qids) * val_ratio))
    val_qids = set(np.random.choice(qids, size=n_val, replace=False))
    train_qids = set(qids) - val_qids

    train_questions = [qid_to_question[qid] for qid in qids if qid in train_qids]
    val_questions = [qid_to_question[qid] for qid in qids if qid in val_qids]

    return train_questions, val_questions


def loo_folds(questions: list[dict]) -> list[tuple[list[dict], list[dict]]]:
    """Generate leave-one-question-out folds."""
    folds = []
    for i, val_q in enumerate(questions):
        train_qs = questions[:i] + questions[i+1:]
        folds.append((train_qs, [val_q]))
    return folds


def write_jsonl(questions: list[dict], path: Path):
    """Write questions to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")


# -----------------------------------------------------------------------------
# Training and evaluation for a single variant (SAME path for all)
# -----------------------------------------------------------------------------

def train_and_evaluate_variant(
    train_questions: list[dict],
    val_questions: list[dict],
    variant: VariantConfig,
    config: ExperimentConfig,
    tmp_dir: Path,
    out_dir: Path,
    seed: int,
    fold_idx: int = 0,
) -> dict[str, dict[str, float]]:
    """
    Train a single variant and evaluate on BOTH training and held-out questions.
    Returns dict with 'train' and 'val' metrics.
    """
    # Write train/val data to temporary files
    train_path = tmp_dir / "train.jsonl"
    val_path = tmp_dir / "val.jsonl"
    write_jsonl(train_questions, train_path)
    write_jsonl(val_questions, val_path)

    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Create encoder - SAME for all variants (CommutativeEncoder for commutative, ArgumentEncoder for others)
    embed_dim = 384
    K_max = 5

    if variant.mode == "commutative":
        encoder = CommutativeEncoder(embed_dim, K_max).to(config.device)
    else:
        encoder = ArgumentEncoder(
            embed_dim=embed_dim,
            K_max=K_max,
            mode=variant.mode,
            strength_init=variant.strength_init,
        ).to(config.device)

    # Create datasets - when using separate train/val files, use val_ratio=0.0 for train, 1.0 for val
    train_dataset = BeliefDataset(
        str(train_path), encoder, K_max=K_max, split="train",
        val_ratio=0.0, seed=seed, device=config.device,
        init_coherence=variant.init_coherence, pair_mode=True
    )
    val_dataset = BeliefDataset(
        str(val_path), encoder, K_max=K_max, split="val",
        val_ratio=1.0, seed=seed, device=config.device,
        init_coherence=variant.init_coherence, pair_mode=True
    )

    # Single-sequence datasets for evaluation (needed for evaluate())
    train_dataset_seq = BeliefDataset(
        str(train_path), encoder, K_max=K_max, split="train",
        val_ratio=0.0, seed=seed, device=config.device,
        init_coherence=variant.init_coherence, pair_mode=False
    )
    val_dataset_seq = BeliefDataset(
        str(val_path), encoder, K_max=K_max, split="val",
        val_ratio=1.0, seed=seed, device=config.device,
        init_coherence=variant.init_coherence, pair_mode=False
    )

    # Check if there are order pairs
    has_pairs = len(train_dataset) > 0 and len(val_dataset) > 0

    # Adjust batch size to not exceed number of training questions (avoid under-training)
    n_train_questions = len(set(q["qid"] for q in train_questions))
    effective_batch_size = min(config.batch_size, max(1, n_train_questions))
    if effective_batch_size != config.batch_size:
        print(f"  Adjusted batch size from {config.batch_size} to {effective_batch_size} (n_train_questions={n_train_questions})")

    train_loader = DataLoader(train_dataset_seq, batch_size=effective_batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset_seq, batch_size=effective_batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)

    if has_pairs:
        train_pair_loader = DataLoader(train_dataset, batch_size=effective_batch_size, shuffle=True,
                                       collate_fn=collate_pair_fn, num_workers=0)
        val_pair_loader = DataLoader(val_dataset, batch_size=effective_batch_size, shuffle=False,
                                     collate_fn=collate_pair_fn, num_workers=0)
    else:
        train_pair_loader = None
        val_pair_loader = None

    # Train config - NO early stopping (patience=0), report FINAL epoch only
    train_config = TrainConfig(
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        seed=seed,
        device=config.device,
        checkpoint_dir=str(out_dir / "checkpoints" / variant.name / f"fold_{fold_idx}"),
        wandb=False,
        run_baseline=False,
        patience=config.patience,  # 0 = off
        fair_comparison=True,  # Phase 3: fair comparison mode - no early stopping, no best model reloading
        pair_every_n_steps=1 if has_pairs else 5,
        strength_cap=config.strength_cap,
        log_every=config.log_every,
        verbose=config.verbose,
        strength_init=variant.strength_init,
        init_coherence=variant.init_coherence,
        # Loss weights
        step_loss_weight=1.0,
        final_loss_weight=2.0,
        neutral_loss_weight=1.0,
        order_loss_weight=1.0 if has_pairs else 0.0,
        strength_reg_weight=1.0,
        validity_loss_weight=0.1,
        born_floor_weight=0.5,
        born_floor=0.05,
    )

    # Train ALL variants through the SAME train() path
    results = train(
        encoder, train_loader, val_loader, train_config,
        val_pair_loader=val_pair_loader,
        train_pair_loader=train_pair_loader,
    )

    # Get FINAL epoch metrics from history (not best model)
    # history contains epoch logs with val_* metrics for each epoch
    history = results["history"]
    if history:
        final_epoch = history[-1]
        val_metrics = {k.replace("val_", ""): v for k, v in final_epoch.items() if k.startswith("val_")}
        # Also need to evaluate on train set at final epoch
        # We'll run a quick eval on train set (this is the model at final epoch since train() doesn't reload best)
        encoder.eval()
        train_metrics = evaluate(encoder, train_loader, train_config, train_pair_loader if has_pairs else None)
    else:
        # Fallback
        encoder.eval()
        val_metrics = evaluate(encoder, val_loader, train_config, val_pair_loader)
        train_metrics = evaluate(encoder, train_loader, train_config, train_pair_loader if has_pairs else None)

    return {
        "train": {
            "final_kl_floored": train_metrics["val_final_kl_floored"],
            "final_kl_raw": train_metrics["val_final_kl_raw"],
            "mean_kl_floored": train_metrics["val_mean_kl_floored"],
            "mean_kl_raw": train_metrics["val_mean_kl_raw"],
            "argmax_acc": train_metrics["val_argmax_acc"],
            "neutral_tv": train_metrics["val_neutral_tv"],
            "mean_vn_entropy": train_metrics["val_mean_vn_entropy"],
            "mean_shannon_entropy": train_metrics["val_mean_shannon_entropy"],
            "mean_norm_shannon_entropy": train_metrics["val_mean_norm_shannon_entropy"],
            "mean_purity": train_metrics["val_mean_purity"],
            "mean_coherence_l1": train_metrics["val_mean_coherence_l1"],
            "mean_strength": train_metrics["val_mean_strength"],
            "mean_born": train_metrics["val_mean_born"],
            "order_gap": train_metrics.get("val_order_gap", 0.0),
            "order_leak": train_metrics.get("val_order_leak", 0.0),
        },
        "val": {
            "final_kl_floored": val_metrics.get("final_kl_floored", val_metrics.get("val_final_kl_floored", 0.0)),
            "final_kl_raw": val_metrics.get("final_kl_raw", val_metrics.get("val_final_kl_raw", 0.0)),
            "mean_kl_floored": val_metrics.get("mean_kl_floored", val_metrics.get("val_mean_kl_floored", 0.0)),
            "mean_kl_raw": val_metrics.get("mean_kl_raw", val_metrics.get("val_mean_kl_raw", 0.0)),
            "argmax_acc": val_metrics.get("argmax_acc", val_metrics.get("val_argmax_acc", 0.0)),
            "neutral_tv": val_metrics.get("neutral_tv", val_metrics.get("val_neutral_tv", 0.0)),
            "mean_vn_entropy": val_metrics.get("mean_vn_entropy", val_metrics.get("val_mean_vn_entropy", 0.0)),
            "mean_shannon_entropy": val_metrics.get("mean_shannon_entropy", val_metrics.get("val_mean_shannon_entropy", 0.0)),
            "mean_norm_shannon_entropy": val_metrics.get("mean_norm_shannon_entropy", val_metrics.get("val_mean_norm_shannon_entropy", 0.0)),
            "mean_purity": val_metrics.get("mean_purity", val_metrics.get("val_mean_purity", 0.0)),
            "mean_coherence_l1": val_metrics.get("mean_coherence_l1", val_metrics.get("val_mean_coherence_l1", 0.0)),
            "mean_strength": val_metrics.get("mean_strength", val_metrics.get("val_mean_strength", 0.0)),
            "mean_born": val_metrics.get("mean_born", val_metrics.get("val_mean_born", 0.0)),
            "order_gap": val_metrics.get("order_gap", val_metrics.get("val_order_gap", 0.0)),
            "order_leak": val_metrics.get("order_leak", val_metrics.get("val_order_leak", 0.0)),
        }
    }


# -----------------------------------------------------------------------------
# Bootstrap confidence intervals
# -----------------------------------------------------------------------------

def bootstrap_ci(values: list[float], confidence: float = 0.95, n_bootstrap: int = 10000) -> tuple[float, float]:
    """Compute bootstrap confidence interval."""
    if len(values) < 2:
        return (float("nan"), float("nan"))

    values = np.array(values)
    n = len(values)
    bootstrap_means = []

    for _ in range(n_bootstrap):
        sample = np.random.choice(values, size=n, replace=True)
        bootstrap_means.append(sample.mean())

    alpha = (1 - confidence) / 2
    lower = np.percentile(bootstrap_means, 100 * alpha)
    upper = np.percentile(bootstrap_means, 100 * (1 - alpha))

    return (float(lower), float(upper))


def mean_std_ci(values: list[float]) -> dict[str, float]:
    """Compute mean, std, and 95% bootstrap CI."""
    if not values:
        return {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}

    values = np.array(values)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    ci_lower, ci_upper = bootstrap_ci(values)

    return {
        "mean": mean,
        "std": std,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


# -----------------------------------------------------------------------------
# Main experiment
# -----------------------------------------------------------------------------

def run_experiment(config: ExperimentConfig) -> dict[str, Any]:
    """Run the full experiment."""
    print(f"Loading data from {config.data_path}")
    questions = load_questions(config.data_path)
    print(f"Loaded {len(questions)} questions")

    # Load splits if provided
    test_qids = set()
    if config.splits_path:
        print(f"Loading splits from {config.splits_path}")
        splits = load_splits(Path(config.splits_path))
        test_qids = set(splits.get("test", []))
        train_val_qids = set(splits.get("train", [])) | set(splits.get("val", []))
        # Filter questions to only train+val for cross-validation
        questions = [q for q in questions if q["qid"] in train_val_qids]
        print(f"Using train+val for CV: {len(questions)} questions (test split has {len(test_qids)} questions, kept untouched)")

    # Generate folds
    if config.cv == "loo":
        folds = loo_folds(questions)
        print(f"Using LOO cross-validation: {len(folds)} folds")
    else:  # split
        folds = []
        for seed in range(config.seeds):
            train_qs, val_qs = split_questions(questions, config.val_ratio, seed)
            folds.append((train_qs, val_qs))
        print(f"Using split cross-validation: {len(folds)} seeds")

    # Run experiment for each fold/seed and variant
    all_results = defaultdict(lambda: defaultdict(lambda: {"train": [], "val": []}))

    for fold_idx, (train_qs, val_qs) in enumerate(folds):
        print(f"\n{'='*60}")
        print(f"Fold {fold_idx + 1}/{len(folds)}")
        print(f"Train questions: {[q['qid'] for q in train_qs]}")
        print(f"Val questions: {[q['qid'] for q in val_qs]}")
        print(f"{'='*60}")

        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            # All metric names we track
    ALL_METRICS = [
        "final_kl_floored", "final_kl_raw", "mean_kl_floored", "mean_kl_raw",
        "argmax_acc", "neutral_tv",
        "mean_vn_entropy", "mean_shannon_entropy", "mean_norm_shannon_entropy",
        "mean_purity", "mean_coherence_l1",
        "mean_strength", "mean_born",
        "order_gap", "order_leak",
    ]

    for variant in VARIANTS:
        print(f"\n--- Training {variant.name} ---")
        try:
            metrics = train_and_evaluate_variant(
                train_qs, val_qs, variant, config, tmp_path, Path(config.out_dir),
                seed=config.seeds * fold_idx + hash(variant.name) % 1000,
                fold_idx=fold_idx
            )
            for split in ["train", "val"]:
                for metric_name, value in metrics[split].items():
                    all_results[variant.name][metric_name][split].append(value)
            # Print key metrics
            print(f"  train_final_kl_floored: {metrics['train']['final_kl_floored']:.4f}")
            print(f"  train_final_kl_raw: {metrics['train']['final_kl_raw']:.4f}")
            print(f"  train_argmax_acc: {metrics['train']['argmax_acc']:.4f}")
            print(f"  train_order_gap: {metrics['train']['order_gap']:.4f}")
            print(f"  train_order_leak: {metrics['train']['order_leak']:.4f}")
            print(f"  train_mean_vn_entropy: {metrics['train']['mean_vn_entropy']:.4f}")
            print(f"  train_mean_shannon_entropy: {metrics['train']['mean_shannon_entropy']:.4f}")
            print(f"  train_mean_purity: {metrics['train']['mean_purity']:.4f}")
            print(f"  train_mean_coherence_l1: {metrics['train']['mean_coherence_l1']:.4f}")
            print(f"  val_final_kl_floored: {metrics['val']['final_kl_floored']:.4f}")
            print(f"  val_final_kl_raw: {metrics['val']['final_kl_raw']:.4f}")
            print(f"  val_argmax_acc: {metrics['val']['argmax_acc']:.4f}")
            print(f"  val_order_gap: {metrics['val']['order_gap']:.4f}")
            print(f"  val_order_leak: {metrics['val']['order_leak']:.4f}")
            print(f"  val_mean_vn_entropy: {metrics['val']['mean_vn_entropy']:.4f}")
            print(f"  val_mean_shannon_entropy: {metrics['val']['mean_shannon_entropy']:.4f}")
            print(f"  val_mean_purity: {metrics['val']['mean_purity']:.4f}")
            print(f"  val_mean_coherence_l1: {metrics['val']['mean_coherence_l1']:.4f}")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            for split in ["train", "val"]:
                for metric_name in ALL_METRICS:
                    all_results[variant.name][metric_name][split].append(float("nan"))

    # Compute summary statistics
    summary = {}
    for variant_name in all_results:
        summary[variant_name] = {}
        for metric_name in ALL_METRICS:
            summary[variant_name][metric_name] = {
                "train": mean_std_ci(all_results[variant_name][metric_name]["train"]),
                "val": mean_std_ci(all_results[variant_name][metric_name]["val"]),
            }

    # Compute do-nothing baseline (predict prior)
    print("\n--- Computing do-nothing baseline ---")
    do_nothing_kls = []
    for fold_idx, (train_qs, val_qs) in enumerate(folds):
        for val_q in val_qs:
            for seq in val_q.get("sequences", []):
                prior = np.array(val_q["prior"])
                final_target = np.array(seq["final_target"])
                kl = np.sum(final_target * np.log((final_target + 1e-8) / (prior + 1e-8)))
                do_nothing_kls.append(kl)

    do_nothing_summary = mean_std_ci(do_nothing_kls)
    summary["do_nothing"] = {
        "final_kl_floored": {"train": do_nothing_summary, "val": do_nothing_summary},
        "final_kl_raw": {"train": do_nothing_summary, "val": do_nothing_summary},
        "mean_kl_floored": {"train": do_nothing_summary, "val": do_nothing_summary},
        "mean_kl_raw": {"train": do_nothing_summary, "val": do_nothing_summary},
        "argmax_acc": {"train": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
                       "val": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}},
        "neutral_tv": {"train": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
                       "val": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}},
        "mean_vn_entropy": {"train": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
                            "val": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}},
        "mean_shannon_entropy": {"train": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
                                 "val": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}},
        "mean_norm_shannon_entropy": {"train": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
                                      "val": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}},
        "mean_purity": {"train": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
                        "val": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}},
        "mean_coherence_l1": {"train": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
                              "val": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}},
        "mean_strength": {"train": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
                          "val": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}},
        "mean_born": {"train": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
                      "val": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}},
        "order_gap": {"train": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
                      "val": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}},
        "order_leak": {"train": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
                       "val": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}},
    }

    print(f"Do-nothing KL (floored): {do_nothing_summary['mean']:.4f} ± {do_nothing_summary['std']:.4f}")

    # Paired comparison: quantum - commutative per fold on val
    print("\n--- Paired comparison (quantum - commutative) ---")
    paired = {}
    for metric in ["final_kl_floored", "final_kl_raw", "argmax_acc", "order_gap", "mean_vn_entropy", "mean_shannon_entropy", "mean_purity", "mean_coherence_l1"]:
        quantum_vals = all_results["quantum"][metric]["val"]
        commutative_vals = all_results["commutative"][metric]["val"]
        if len(quantum_vals) == len(commutative_vals) and len(quantum_vals) > 0:
            diffs = [q - c for q, c in zip(quantum_vals, commutative_vals)]
            paired[metric] = {
                "per_fold_diff": diffs,
                "mean_diff": float(np.mean(diffs)),
                "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
                **mean_std_ci(diffs),
            }
            print(f"  {metric}: mean diff = {paired[metric]['mean_diff']:.4f} ± {paired[metric]['std_diff']:.4f} [{paired[metric]['ci_lower']:.4f}, {paired[metric]['ci_upper']:.4f}]")

    # Count held-out order pairs per fold
    n_heldout_pairs_per_fold = []
    for fold_idx, (train_qs, val_qs) in enumerate(folds):
        n_pairs = 0
        for val_q in val_qs:
            seqs = val_q.get("sequences", [])
            # Count order pairs (sequences with same qid but different order)
            # For synthetic data, each question has pairs of (A then B) vs (B then A)
            # We count unique order pairs
            qid_groups = defaultdict(list)
            for seq in seqs:
                qid_groups[seq.get("pair_id", "none")].append(seq)
            for pair_id, pair_seqs in qid_groups.items():
                if len(pair_seqs) == 2:
                    n_pairs += 1
        n_heldout_pairs_per_fold.append(n_pairs)
    total_heldout_pairs = sum(n_heldout_pairs_per_fold)
    print(f"Held-out order pairs per fold: {n_heldout_pairs_per_fold}")
    print(f"Total held-out order pairs: {total_heldout_pairs}")

    return {
        "config": asdict(config),
        "raw_results": {k: {mk: dict(mv) for mk, mv in v.items()} for k, v in all_results.items()},
        "summary": summary,
        "paired_comparison": paired,
        "n_heldout_pairs_per_fold": n_heldout_pairs_per_fold,
        "total_heldout_pairs": total_heldout_pairs,
    }


# -----------------------------------------------------------------------------
# Output formatting - auto-generated from JSON
# -----------------------------------------------------------------------------

def print_results_table(summary: dict[str, Any]):
    """Print a formatted results table to console."""
    print("\n" + "=" * 160)
    print("EXPERIMENT RESULTS (mean +/- std, 95% bootstrap CI)")
    print("=" * 160)

    metrics_order = [
        "final_kl_floored", "final_kl_raw", "mean_kl_floored", "mean_kl_raw",
        "argmax_acc", "neutral_tv",
        "mean_vn_entropy", "mean_shannon_entropy", "mean_norm_shannon_entropy",
        "mean_purity", "mean_coherence_l1",
        "mean_strength", "mean_born",
        "order_gap", "order_leak",
    ]
    metric_names = [
        "Final KL Floored (lower better)", "Final KL Raw (lower better)",
        "Mean KL Floored (lower better)", "Mean KL Raw (lower better)",
        "Argmax Acc (higher better)", "Neutral TV (lower better)",
        "Mean VN Entropy (higher better)", "Mean Shannon Entropy (higher better)",
        "Mean Norm Shannon Entropy (higher better)", "Mean Purity (lower better)",
        "Mean Coherence L1 (lower better)",
        "Mean Strength", "Mean Born",
        "Order Gap (higher better)", "Order Leak (lower better)",
    ]

    # Header
    header = f"{'Variant':<25}"
    for mn in metric_names:
        header += f"  {mn:>38}"
    print(header)
    print("-" * 160)

    for variant_name in ["quantum", "commutative", "ablation_low_strength", "ablation_no_coherence", "do_nothing"]:
        if variant_name not in summary:
            continue
        row = f"{variant_name:<25}"
        for metric_name in metrics_order:
            m = summary[variant_name][metric_name]["val"]
            if np.isnan(m["mean"]):
                row += f"  {'N/A':>38}"
            else:
                row += f"  {m['mean']:.4f} +/- {m['std']:.4f} [{m['ci_lower']:.4f}, {m['ci_upper']:.4f}]"
        print(row)

    print("=" * 160)


def save_json_results(results: dict[str, Any], out_dir: Path):
    """Save results to JSON file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "experiment.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved JSON results to {json_path}")


def save_markdown_results(results: dict[str, Any], out_dir: Path):
    """Save results to Markdown file - AUTO-GENERATED from JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "experiment.md"

    with open(md_path, "w", encoding="utf-8") as f:
        # Header with config
        f.write("# Reflective Reasoner - Generalization Experiment Results\n\n")
        cfg = results["config"]
        f.write(f"**Data:** {cfg['data_path']}  \n")
        f.write(f"**CV Method:** {cfg['cv']}  \n")
        f.write(f"**Epochs:** {cfg['epochs']}  \n")
        f.write(f"**Learning Rate:** {cfg['lr']}  \n")
        f.write(f"**Seeds/Folds:** {cfg['seeds'] if cfg['cv'] == 'split' else 'LOO'}  \n")
        early_stop_status = "OFF" if cfg.get('no_early_stop', True) or cfg['patience'] == 0 else f"ON (patience={cfg['patience']})"
        f.write(f"**Early Stopping:** {early_stop_status}  \n")
        f.write(f"**Batch Size:** {cfg['batch_size']}  \n")
        f.write(f"**Strength Cap:** {cfg['strength_cap']}  \n\n")

        # Held-out pairs info
        f.write(f"**Held-out order pairs (total):** {results['total_heldout_pairs']}  \n")
        f.write(f"**Held-out order pairs per fold:** {results['n_heldout_pairs_per_fold']}  \n\n")

        # Summary table - VAL (held-out)
        f.write("## Summary: Held-Out (Validation) Metrics\n\n")

        metrics_order = [
            "final_kl_floored", "final_kl_raw", "mean_kl_floored", "mean_kl_raw",
            "argmax_acc", "neutral_tv",
            "mean_vn_entropy", "mean_shannon_entropy", "mean_norm_shannon_entropy",
            "mean_purity", "mean_coherence_l1",
            "mean_strength", "mean_born",
            "order_gap", "order_leak",
        ]
        metric_headers = [
            "Final KL Floored (lower better)", "Final KL Raw (lower better)",
            "Mean KL Floored (lower better)", "Mean KL Raw (lower better)",
            "Argmax Acc (higher better)", "Neutral TV (lower better)",
            "Mean VN Entropy (higher better)", "Mean Shannon Entropy (higher better)",
            "Mean Norm Shannon Entropy (higher better)", "Mean Purity (lower better)",
            "Mean Coherence L1 (lower better)",
            "Mean Strength", "Mean Born",
            "Order Gap (higher better)", "Order Leak (lower better)",
        ]

        # Write header row
        f.write("| Variant ")
        for h in metric_headers:
            f.write(f"| {h} ")
        f.write("|\n")

        # Write separator
        f.write("|---------")
        for _ in metric_headers:
            f.write("|----------------------------")
        f.write("|\n")

        for variant_name in ["quantum", "commutative", "ablation_low_strength", "ablation_no_coherence", "do_nothing"]:
            if variant_name not in results["summary"]:
                continue
            row = f"| {variant_name} "
            for metric_name in metrics_order:
                m = results["summary"][variant_name][metric_name]["val"]
                if np.isnan(m["mean"]):
                    row += "| N/A "
                else:
                    row += f"| {m['mean']:.4f} +/- {m['std']:.4f} [{m['ci_lower']:.4f}, {m['ci_upper']:.4f}] "
            row += "|\n"
            f.write(row)

        f.write("\n")

        # Summary table - TRAIN
        f.write("## Summary: Training Metrics (for overfitting check)\n\n")
        f.write("| Variant ")
        for h in metric_headers:
            f.write(f"| {h} ")
        f.write("|\n")
        f.write("|---------")
        for _ in metric_headers:
            f.write("|----------------------------")
        f.write("|\n")

        for variant_name in ["quantum", "commutative", "ablation_low_strength", "ablation_no_coherence", "do_nothing"]:
            if variant_name not in results["summary"]:
                continue
            row = f"| {variant_name} "
            for metric_name in metrics_order:
                m = results["summary"][variant_name][metric_name]["train"]
                if np.isnan(m["mean"]):
                    row += "| N/A "
                else:
                    row += f"| {m['mean']:.4f} +/- {m['std']:.4f} [{m['ci_lower']:.4f}, {m['ci_upper']:.4f}] "
            row += "|\n"
            f.write(row)

        f.write("\n")

        # Paired comparison
        f.write("## Paired Comparison: Quantum - Commutative (per fold, held-out)\n\n")
        f.write("| Metric | Mean Diff | Std Diff | 95% CI Lower | 95% CI Upper | Per-Fold Diffs |\n")
        f.write("|--------|-----------|----------|--------------|--------------|----------------|\n")

        paired_metrics = ["final_kl_floored", "final_kl_raw", "argmax_acc", "order_gap", "mean_vn_entropy", "mean_shannon_entropy", "mean_purity", "mean_coherence_l1"]
        for metric in paired_metrics:
            if metric in results.get("paired_comparison", {}):
                pc = results["paired_comparison"][metric]
                diffs_str = ", ".join(f"{d:.4f}" for d in pc["per_fold_diff"])
                f.write(f"| {metric} | {pc['mean_diff']:.4f} | {pc['std_diff']:.4f} | {pc['ci_lower']:.4f} | {pc['ci_upper']:.4f} | [{diffs_str}] |\n")

        f.write("\n")

        # Raw data
        f.write("## Raw Data (per fold)\n\n")
        for variant_name, metrics in results["raw_results"].items():
            f.write(f"### {variant_name}\n\n")
            for metric_name, splits in metrics.items():
                f.write(f"- **{metric_name}**:\n")
                f.write(f"  - train: {splits['train']}\n")
                f.write(f"  - val: {splits['val']}\n")
            f.write("\n")

    print(f"Saved Markdown results to {md_path}")


def save_plots(results: dict[str, Any], out_dir: Path):
    """Save bar charts with error bars if matplotlib is available."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib not available, skipping plots")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    variants = ["quantum", "commutative", "ablation_low_strength", "ablation_no_coherence"]
    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D"]

    # Plot 1: Final KL (val) - floored
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(variants))
    means = [results["summary"][v]["final_kl_floored"]["val"]["mean"] for v in variants]
    stds = [results["summary"][v]["final_kl_floored"]["val"]["std"] for v in variants]
    cis_lower = [results["summary"][v]["final_kl_floored"]["val"]["ci_lower"] for v in variants]
    cis_upper = [results["summary"][v]["final_kl_floored"]["val"]["ci_upper"] for v in variants]

    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor="black", linewidth=0.5,
                  label="Mean ± Std")
    ax.errorbar(x, means, yerr=[np.array(means) - np.array(cis_lower), np.array(cis_upper) - np.array(means)],
                fmt="none", color="black", capsize=3, linewidth=1, label="95% CI")

    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=15, ha="right")
    ax.set_ylabel("Final KL Divergence (floored)")
    ax.set_title("Final KL on Held-Out Questions (Lower is Better)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "experiment_kl.png", dpi=150)
    plt.close()

    # Plot 2: Order Gap (val)
    fig, ax = plt.subplots(figsize=(8, 5))
    means = [results["summary"][v]["order_gap"]["val"]["mean"] for v in variants]
    stds = [results["summary"][v]["order_gap"]["val"]["std"] for v in variants]
    cis_lower = [results["summary"][v]["order_gap"]["val"]["ci_lower"] for v in variants]
    cis_upper = [results["summary"][v]["order_gap"]["val"]["ci_upper"] for v in variants]

    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor="black", linewidth=0.5)
    ax.errorbar(x, means, yerr=[np.array(means) - np.array(cis_lower), np.array(cis_upper) - np.array(means)],
                fmt="none", color="black", capsize=3, linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=15, ha="right")
    ax.set_ylabel("Order Gap (TV)")
    ax.set_title("Order Gap on Held-Out Questions (Higher is Better for Quantum)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "experiment_order_gap.png", dpi=150)
    plt.close()

    # Plot 3: Combined - KL and Order Gap side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # KL (floored)
    means_kl = [results["summary"][v]["final_kl_floored"]["val"]["mean"] for v in variants]
    stds_kl = [results["summary"][v]["final_kl_floored"]["val"]["std"] for v in variants]
    cis_lower_kl = [results["summary"][v]["final_kl_floored"]["val"]["ci_lower"] for v in variants]
    cis_upper_kl = [results["summary"][v]["final_kl_floored"]["val"]["ci_upper"] for v in variants]

    ax1.bar(x, means_kl, yerr=stds_kl, capsize=5, color=colors, edgecolor="black", linewidth=0.5)
    ax1.errorbar(x, means_kl, yerr=[np.array(means_kl) - np.array(cis_lower_kl), np.array(cis_upper_kl) - np.array(means_kl)],
                 fmt="none", color="black", capsize=3, linewidth=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(variants, rotation=15, ha="right")
    ax1.set_ylabel("Final KL (floored)")
    ax1.set_title("Final KL (Lower is Better)")
    ax1.grid(axis="y", alpha=0.3)

    # Order Gap
    means_og = [results["summary"][v]["order_gap"]["val"]["mean"] for v in variants]
    stds_og = [results["summary"][v]["order_gap"]["val"]["std"] for v in variants]
    cis_lower_og = [results["summary"][v]["order_gap"]["val"]["ci_lower"] for v in variants]
    cis_upper_og = [results["summary"][v]["order_gap"]["val"]["ci_upper"] for v in variants]

    ax2.bar(x, means_og, yerr=stds_og, capsize=5, color=colors, edgecolor="black", linewidth=0.5)
    ax2.errorbar(x, means_og, yerr=[np.array(means_og) - np.array(cis_lower_og), np.array(cis_upper_og) - np.array(means_og)],
                 fmt="none", color="black", capsize=3, linewidth=1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(variants, rotation=15, ha="right")
    ax2.set_ylabel("Order Gap (TV)")
    ax2.set_title("Order Gap (Higher is Better)")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "experiment.png", dpi=150)
    plt.close()

    print(f"Saved plots to {out_dir}/experiment.png, experiment_kl.png, experiment_order_gap.png")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run generalization experiment")
    parser.add_argument("--data", type=str, required=True, help="Path to JSONL data file")
    parser.add_argument("--splits", type=str, default=None, help="Path to splits.json for fixed train/val/test (test kept untouched)")
    parser.add_argument("--seeds", type=int, default=3, help="Number of seeds for split CV (default 3)")
    parser.add_argument("--epochs", type=int, default=150, help="Training epochs (default 150)")
    parser.add_argument("--cv", type=str, default="loo", choices=["split", "loo"],
                        help="Cross-validation method: split or loo (default loo)")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio for split CV (default 0.2)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default 16, will be capped at n_train_questions)")
    parser.add_argument("--lr", type=float, default=3e-3, help="Learning rate (default 3e-3)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (default cpu)")
    parser.add_argument("--patience", type=int, default=0, help="Early stopping patience, 0=off (default 0)")
    parser.add_argument("--log-every", type=int, default=10, help="Print epoch summary every N epochs (default 10)")
    parser.add_argument("--verbose", action="store_true", help="Print per-step logs")
    parser.add_argument("--out", type=str, default="results", help="Output directory (default results)")
    parser.add_argument("--no-early-stop", action="store_true", default=True, help="Disable early stopping (default ON)")
    parser.add_argument("--metric-source", type=str, default="expressed", choices=["expressed", "internal"],
                        help="Metric source: 'expressed' uses stance_probs (what LM says), 'internal' uses belief_probs (internal belief state). PlainLM has no internal state so falls back to expressed. (default expressed)")

    args = parser.parse_args()

    # Validate data file
    if not Path(args.data).exists():
        print(f"Error: Data file not found: {args.data}")
        sys.exit(1)

    config = ExperimentConfig(
        data_path=args.data,
        splits_path=args.splits,
        seeds=args.seeds,
        epochs=args.epochs,
        cv=args.cv,
        val_ratio=args.val_ratio,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        patience=args.patience,
        log_every=args.log_every,
        verbose=args.verbose,
        out_dir=args.out,
        no_early_stop=args.no_early_stop,
        metric_source=args.metric_source,
    )

    # Run experiment
    print("Starting experiment...")
    results = run_experiment(config)

    # Print and save results
    print_results_table(results["summary"])
    save_json_results(results, Path(config.out_dir))
    save_markdown_results(results, Path(config.out_dir))
    save_plots(results, Path(config.out_dir))

    print("\nExperiment complete!")


if __name__ == "__main__":
    main()
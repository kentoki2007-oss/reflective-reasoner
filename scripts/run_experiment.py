#!/usr/bin/env python3
"""
Generalization test for Reflective Reasoner.

Runs cross-validation experiments comparing quantum model variants and commutative baseline.

Usage:
    python scripts/run_experiment.py --data data/batch1.jsonl --cv loo --epochs 80
    python scripts/run_experiment.py --data data/belief.jsonl --cv split --epochs 50 --seeds 5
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
    _masked_kl_div,
    CommutativeEncoder,
)


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """Configuration for the experiment."""
    data_path: str
    seeds: int = 5
    epochs: int = 80
    cv: str = "loo"  # "split" or "loo"
    val_ratio: float = 0.2
    batch_size: int = 16
    lr: float = 3e-4
    device: str = "cpu"
    strength_cap: float = 0.9
    patience: int = 15
    log_every: int = 10
    verbose: bool = False
    out_dir: str = "results"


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
    is_baseline: bool = False


VARIANTS = [
    VariantConfig("quantum", "soft_projector", 0.5, 1.0),
    VariantConfig("commutative", "commutative", 0.05, 0.0, is_baseline=True),
    VariantConfig("ablation_low_strength", "soft_projector", 0.05, 0.0),
    VariantConfig("ablation_no_coherence", "soft_projector", 0.5, 0.0),
]


# -----------------------------------------------------------------------------
# Data loading and splitting
# -----------------------------------------------------------------------------

def load_questions(data_path: str) -> list[dict[str, Any]]:
    """Load all questions from JSONL file."""
    questions = []
    with open(data_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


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
    with open(path, "w") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")


# -----------------------------------------------------------------------------
# Training and evaluation for a single variant
# -----------------------------------------------------------------------------

def train_and_evaluate_variant(
    train_questions: list[dict],
    val_questions: list[dict],
    variant: VariantConfig,
    config: ExperimentConfig,
    tmp_dir: Path,
    seed: int,
) -> dict[str, float]:
    """Train a single variant and evaluate on held-out questions."""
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

    # Create encoder
    embed_dim = 384
    K_max = 5

    if variant.is_baseline:
        encoder = CommutativeEncoder(embed_dim, K_max).to(config.device)
        # For commutative baseline, we use a simpler training approach
        # But we can still use the same train function with a wrapper
    else:
        encoder = ArgumentEncoder(
            embed_dim=embed_dim,
            K_max=K_max,
            mode=variant.mode,
            strength_init=variant.strength_init,
        ).to(config.device)

    # Create datasets - when using separate train/val files, use val_ratio=1.0 for val to get all questions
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

    # Also need single-sequence datasets for evaluation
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

    train_loader = DataLoader(train_dataset_seq, batch_size=config.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset_seq, batch_size=config.batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)

    if has_pairs:
        train_pair_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True,
                                       collate_fn=collate_pair_fn, num_workers=0)
        val_pair_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False,
                                     collate_fn=collate_pair_fn, num_workers=0)
    else:
        train_pair_loader = None
        val_pair_loader = None

    # Train config
    train_config = TrainConfig(
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        seed=seed,
        device=config.device,
        checkpoint_dir=str(tmp_dir / "checkpoints" / variant.name),
        wandb=False,
        run_baseline=False,
        patience=config.patience,
        pair_every_n_steps=1 if has_pairs else 5,
        strength_cap=config.strength_cap,
        log_every=config.log_every,
        verbose=config.verbose,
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

    if variant.is_baseline:
        # Train commutative baseline using simplified approach
        return train_and_evaluate_commutative_baseline(
            train_loader, val_loader, val_pair_loader, train_config, embed_dim, K_max, seed
        )

    # Train quantum model
    results = train(
        encoder, train_loader, val_loader, train_config,
        val_pair_loader=val_pair_loader,
        train_pair_loader=train_pair_loader,
    )

    # Evaluate on held-out questions (already done in train, but let's be explicit)
    encoder.eval()
    metrics = evaluate(encoder, val_loader, train_config, val_pair_loader)

    return {
        "val_final_kl": metrics["val_final_kl"],
        "val_argmax_acc": metrics["val_argmax_acc"],
        "val_order_gap": metrics.get("val_order_gap", 0.0),
        "val_order_leak": metrics.get("val_order_leak", 0.0),
    }


def train_and_evaluate_commutative_baseline(
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_pair_loader: DataLoader | None,
    config: TrainConfig,
    embed_dim: int,
    K_max: int,
    seed: int,
) -> dict[str, float]:
    """Train and evaluate the commutative baseline."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    baseline_encoder = CommutativeEncoder(embed_dim, K_max).to(config.device)
    optimizer = torch.optim.AdamW(
        baseline_encoder.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    best_val = float("inf")
    best_metrics = None

    for epoch in range(config.epochs):
        baseline_encoder.train()
        for batch in train_loader:
            for key, val in batch.items():
                if isinstance(val, torch.Tensor):
                    batch[key] = val.to(config.device)

            optimizer.zero_grad()

            B = batch["arg_embs"].shape[0]
            rho = batch["rho_0"].to(config.device)

            for t in range(batch["arg_embs"].shape[1]):
                active = t < batch["seq_lens"]
                if not active.any():
                    break
                arg_emb_t = batch["arg_embs"][active, t]
                stance_embs_active = batch["stance_embs"][active]
                stance_mask_active = batch["stance_mask"][active]

                M, _ = baseline_encoder(arg_emb_t, stance_embs_active, stance_mask_active)
                rho_active = rho[active]
                rho_new, _ = apply_measurement(rho_active, M)
                rho[active] = rho_new

            final_probs = stance_probs(rho)
            loss = _masked_kl_div(batch["final_targets"], final_probs, batch["stance_mask"], eps=0.02).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(baseline_encoder.parameters(), config.grad_clip)
            optimizer.step()

        # Validate
        baseline_encoder.eval()
        with torch.no_grad():
            val_metrics = evaluate(baseline_encoder, val_loader, config, val_pair_loader)

        val_loss = val_metrics["val_final_kl"]
        if val_loss < best_val:
            best_val = val_loss
            best_metrics = val_metrics

    return {
        "val_final_kl": best_metrics["val_final_kl"] if best_metrics else float("inf"),
        "val_argmax_acc": best_metrics["val_argmax_acc"] if best_metrics else 0.0,
        "val_order_gap": best_metrics.get("val_order_gap", 0.0) if best_metrics else 0.0,
        "val_order_leak": best_metrics.get("val_order_leak", 0.0) if best_metrics else 0.0,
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
    all_results = defaultdict(lambda: defaultdict(list))

    for fold_idx, (train_qs, val_qs) in enumerate(folds):
        print(f"\n{'='*60}")
        print(f"Fold {fold_idx + 1}/{len(folds)}")
        print(f"Train questions: {[q['qid'] for q in train_qs]}")
        print(f"Val questions: {[q['qid'] for q in val_qs]}")
        print(f"{'='*60}")

        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            for variant in VARIANTS:
                print(f"\n--- Training {variant.name} ---")
                try:
                    metrics = train_and_evaluate_variant(
                        train_qs, val_qs, variant, config, tmp_path,
                        seed=config.seeds * fold_idx  # Different seed per fold
                    )
                    for metric_name, value in metrics.items():
                        all_results[variant.name][metric_name].append(value)
                    print(f"  val_final_kl: {metrics['val_final_kl']:.4f}")
                    print(f"  val_argmax_acc: {metrics['val_argmax_acc']:.4f}")
                    print(f"  val_order_gap: {metrics['val_order_gap']:.4f}")
                    print(f"  val_order_leak: {metrics['val_order_leak']:.4f}")
                except Exception as e:
                    print(f"  ERROR: {e}")
                    for metric_name in ["val_final_kl", "val_argmax_acc", "val_order_gap", "val_order_leak"]:
                        all_results[variant.name][metric_name].append(float("nan"))

    # Compute summary statistics
    summary = {}
    for variant_name in all_results:
        summary[variant_name] = {}
        for metric_name in ["val_final_kl", "val_argmax_acc", "val_order_gap", "val_order_leak"]:
            values = all_results[variant_name][metric_name]
            summary[variant_name][metric_name] = mean_std_ci(values)

    # Compute do-nothing baseline (predict prior)
    print("\n--- Computing do-nothing baseline ---")
    do_nothing_kls = []
    for fold_idx, (train_qs, val_qs) in enumerate(folds):
        for val_q in val_qs:
            # Predict prior for each sequence
            for seq in val_q.get("sequences", []):
                prior = np.array(val_q["prior"])
                final_target = np.array(seq["final_target"])
                kl = np.sum(final_target * np.log((final_target + 1e-8) / (prior + 1e-8)))
                do_nothing_kls.append(kl)

    summary["do_nothing"] = {
        "val_final_kl": mean_std_ci(do_nothing_kls),
        "val_argmax_acc": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
        "val_order_gap": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
        "val_order_leak": {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")},
    }

    print(f"Do-nothing KL: {summary['do_nothing']['val_final_kl']['mean']:.4f} ± {summary['do_nothing']['val_final_kl']['std']:.4f}")

    return {
        "config": asdict(config),
        "raw_results": {k: dict(v) for k, v in all_results.items()},
        "summary": summary,
    }


# -----------------------------------------------------------------------------
# Output formatting
# -----------------------------------------------------------------------------

def print_results_table(summary: dict[str, Any]):
    """Print a formatted results table to console."""
    print("\n" + "=" * 100)
    print("EXPERIMENT RESULTS (mean +/- std, 95% bootstrap CI)")
    print("=" * 100)

    metrics_order = ["val_final_kl", "val_argmax_acc", "val_order_gap", "val_order_leak"]
    metric_names = ["Final KL (lower better)", "Argmax Acc (higher better)", "Order Gap (higher better)", "Order Leak (lower better)"]

    # Header
    header = f"{'Variant':<25}"
    for mn in metric_names:
        header += f"  {mn:>28}"
    print(header)
    print("-" * 100)

    for variant_name in ["quantum", "commutative", "ablation_low_strength", "ablation_no_coherence", "do_nothing"]:
        if variant_name not in summary:
            continue
        row = f"{variant_name:<25}"
        for metric_name in metrics_order:
            m = summary[variant_name][metric_name]
            if np.isnan(m["mean"]):
                row += f"  {'N/A':>28}"
            else:
                row += f"  {m['mean']:.4f} +/- {m['std']:.4f} [{m['ci_lower']:.4f}, {m['ci_upper']:.4f}]"
        print(row)

    print("=" * 100)


def save_json_results(results: dict[str, Any], out_dir: Path):
    """Save results to JSON file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "experiment.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved JSON results to {json_path}")


def save_markdown_results(results: dict[str, Any], out_dir: Path):
    """Save results to Markdown file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "experiment.md"

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Reflective Reasoner - Generalization Experiment Results\n\n")
        f.write(f"**Data:** {results['config']['data_path']}  \n")
        f.write(f"**CV Method:** {results['config']['cv']}  \n")
        f.write(f"**Epochs:** {results['config']['epochs']}  \n")
        f.write(f"**Seeds/Folds:** {results['config']['seeds'] if results['config']['cv'] == 'split' else 'LOO'}  \n\n")

        f.write("## Summary Table\n\n")
        f.write("| Variant | Final KL (lower better) | Argmax Acc (higher better) | Order Gap (higher better) | Order Leak (lower better) |\n")
        f.write("|---------|--------------------------|----------------------------|---------------------------|---------------------------|\n")

        metrics_order = ["val_final_kl", "val_argmax_acc", "val_order_gap", "val_order_leak"]
        for variant_name in ["quantum", "commutative", "ablation_low_strength", "ablation_no_coherence", "do_nothing"]:
            if variant_name not in results["summary"]:
                continue
            row = f"| {variant_name} "
            for metric_name in metrics_order:
                m = results["summary"][variant_name][metric_name]
                if np.isnan(m["mean"]):
                    row += "| N/A "
                else:
                    row += f"| {m['mean']:.4f} +/- {m['std']:.4f} [{m['ci_lower']:.4f}, {m['ci_upper']:.4f}] "
            row += "|\n"
            f.write(row)

        f.write("\n## Raw Data\n\n")
        for variant_name, metrics in results["raw_results"].items():
            f.write(f"### {variant_name}\n\n")
            for metric_name, values in metrics.items():
                f.write(f"- **{metric_name}**: {values}\n")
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

    # Plot 1: Final KL
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(variants))
    means = [results["summary"][v]["val_final_kl"]["mean"] for v in variants]
    stds = [results["summary"][v]["val_final_kl"]["std"] for v in variants]
    cis_lower = [results["summary"][v]["val_final_kl"]["ci_lower"] for v in variants]
    cis_upper = [results["summary"][v]["val_final_kl"]["ci_upper"] for v in variants]

    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor="black", linewidth=0.5,
                  label="Mean ± Std")
    # Add CI as error bars
    ax.errorbar(x, means, yerr=[np.array(means) - np.array(cis_lower), np.array(cis_upper) - np.array(means)],
                fmt="none", color="black", capsize=3, linewidth=1, label="95% CI")

    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=15, ha="right")
    ax.set_ylabel("Final KL Divergence")
    ax.set_title("Final KL on Held-Out Questions (Lower is Better)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "experiment_kl.png", dpi=150)
    plt.close()

    # Plot 2: Order Gap
    fig, ax = plt.subplots(figsize=(8, 5))
    means = [results["summary"][v]["val_order_gap"]["mean"] for v in variants]
    stds = [results["summary"][v]["val_order_gap"]["std"] for v in variants]
    cis_lower = [results["summary"][v]["val_order_gap"]["ci_lower"] for v in variants]
    cis_upper = [results["summary"][v]["val_order_gap"]["ci_upper"] for v in variants]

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

    # KL
    means_kl = [results["summary"][v]["val_final_kl"]["mean"] for v in variants]
    stds_kl = [results["summary"][v]["val_final_kl"]["std"] for v in variants]
    cis_lower_kl = [results["summary"][v]["val_final_kl"]["ci_lower"] for v in variants]
    cis_upper_kl = [results["summary"][v]["val_final_kl"]["ci_upper"] for v in variants]

    ax1.bar(x, means_kl, yerr=stds_kl, capsize=5, color=colors, edgecolor="black", linewidth=0.5)
    ax1.errorbar(x, means_kl, yerr=[np.array(means_kl) - np.array(cis_lower_kl), np.array(cis_upper_kl) - np.array(means_kl)],
                 fmt="none", color="black", capsize=3, linewidth=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(variants, rotation=15, ha="right")
    ax1.set_ylabel("Final KL")
    ax1.set_title("Final KL (Lower is Better)")
    ax1.grid(axis="y", alpha=0.3)

    # Order Gap
    means_og = [results["summary"][v]["val_order_gap"]["mean"] for v in variants]
    stds_og = [results["summary"][v]["val_order_gap"]["std"] for v in variants]
    cis_lower_og = [results["summary"][v]["val_order_gap"]["ci_lower"] for v in variants]
    cis_upper_og = [results["summary"][v]["val_order_gap"]["ci_upper"] for v in variants]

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
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds for split CV (default 5)")
    parser.add_argument("--epochs", type=int, default=80, help="Training epochs (default 80)")
    parser.add_argument("--cv", type=str, default="loo", choices=["split", "loo"],
                        help="Cross-validation method: split or loo (default loo)")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio for split CV (default 0.2)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default 16)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (default 3e-4)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (default cpu)")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (default 15)")
    parser.add_argument("--log-every", type=int, default=10, help="Print epoch summary every N epochs (default 10)")
    parser.add_argument("--verbose", action="store_true", help="Print per-step logs")
    parser.add_argument("--out", type=str, default="results", help="Output directory (default results)")

    args = parser.parse_args()

    # Validate data file
    if not Path(args.data).exists():
        print(f"Error: Data file not found: {args.data}")
        sys.exit(1)

    config = ExperimentConfig(
        data_path=args.data,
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
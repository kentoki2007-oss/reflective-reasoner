"""
Loss functions for training the Reflective Reasoner.

All losses work with batched density matrices (B, K, K) and return a scalar loss
plus a dictionary of logged parts for monitoring.

Each loss function is designed to be differentiable and compatible with PyTorch
autograd. They handle both (K, K) and (B, K, K) inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from belief._tensor_utils import (
    ensure_batch,
    masked_kl_div,
    total_variation,
)
from belief.state import stance_probs


def _born_probability_floor(born_probs: Tensor, floor: float = 0.05) -> Tensor:
    """
    Penalize Born probabilities below a floor to prevent impossible sequences.

    Returns mean(relu(log(floor) - log(born_prob))) per batch.
    """
    # born_probs: (B,) or (B, T) where T is number of steps
    if born_probs.dim() == 1:
        born_probs = born_probs.unsqueeze(-1)
    # log(floor) - log(born_prob) = log(floor / born_prob)
    # If born_prob < floor, this is positive; otherwise negative (clamped to 0 by relu)
    penalty = F.relu(torch.log(torch.tensor(floor, device=born_probs.device)) - born_probs.clamp_min(1e-8).log())
    return penalty.mean(dim=-1)


# -----------------------------------------------------------------------------
# Loss functions
# -----------------------------------------------------------------------------

def step_loss(
    rho_sequence: Tensor,
    target_probs: Tensor,
    stance_mask: Tensor,
    label_smoothing: float = 0.02,
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    KL loss at each step: KL(target_probs_t || stance_probs(rho_t)).

    Args:
        rho_sequence: Density matrices at each step, shape (B, T, K, K) or (T, K, K).
        target_probs: Target stance probabilities at each step, shape (B, T, K) or (T, K).
        stance_mask: Boolean mask of valid stances, shape (B, K) or (K,).
        label_smoothing: Label smoothing epsilon for KL divergence.

    Returns:
        Tuple of (scalar_loss, parts_dict).
        parts_dict keys: "step_loss" (scalar), "per_step_kl" (B, T) or (T,).
    """
    # Ensure batch dimension
    if rho_sequence.dim() == 3:
        rho_sequence = rho_sequence.unsqueeze(0)  # (1, T, K, K)
        target_probs = target_probs.unsqueeze(0)  # (1, T, K)

    B, T, K, _ = rho_sequence.shape

    # Compute stance probs for all steps
    # rho_sequence: (B, T, K, K) -> reshape to (B*T, K, K) -> stance_probs -> (B*T, K) -> (B, T, K)
    rho_flat = rho_sequence.view(B * T, K, K)
    probs_flat = stance_probs(rho_flat)  # (B*T, K)
    probs = probs_flat.view(B, T, K)  # (B, T, K)

    # KL divergence per step with masking
    stance_mask_expanded = stance_mask.unsqueeze(1).expand(B, T, K)  # (B, T, K)
    kl_per_step = masked_kl_div(target_probs, probs, stance_mask_expanded, eps=label_smoothing)  # (B, T)

    # Average over steps, then over batch
    loss = kl_per_step.mean()

    return loss, {
        "step_loss": loss.detach(),
        "per_step_kl": kl_per_step.detach(),
    }


def final_loss(
    rho_final: Tensor,
    target_final: Tensor,
    stance_mask: Tensor,
    label_smoothing: float = 0.02,
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    KL loss on the final distribution only.

    Args:
        rho_final: Final density matrix, shape (B, K, K) or (K, K).
        target_final: Target final probabilities, shape (B, K) or (K,).
        stance_mask: Boolean mask of valid stances, shape (B, K) or (K,).
        label_smoothing: Label smoothing epsilon.

    Returns:
        Tuple of (scalar_loss, parts_dict).
    """
    probs = stance_probs(rho_final)  # (B, K) or (K,)
    kl = masked_kl_div(target_final, probs, stance_mask, eps=label_smoothing)  # (B,) or ()
    loss = kl.mean()

    return loss, {
        "final_loss": loss.detach(),
        "final_kl": kl.detach(),
    }


def neutral_loss(
    rho_before: Tensor,
    rho_after: Tensor,
    neutral_mask: Tensor,
    stance_mask: Tensor,
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    Penalize total variation between probs before and after neutral arguments.

    Args:
        rho_before: Density matrices before neutral arguments, shape (B, K, K) or (K, K).
        rho_after: Density matrices after neutral arguments, shape (B, K, K) or (K, K).
        neutral_mask: Boolean mask indicating which are neutral, shape (B,) or ().
        stance_mask: Boolean mask of valid stances, shape (B, K) or (K,).

    Returns:
        Tuple of (scalar_loss, parts_dict).
    """
    # Ensure batch
    rho_before_b, was_batched = ensure_batch(rho_before, expected_dims=3)
    rho_after_b, _ = ensure_batch(rho_after, expected_dims=3)

    B, K, _ = rho_before_b.shape

    if neutral_mask.dim() == 0:
        neutral_mask = neutral_mask.unsqueeze(0).expand(B)
    else:
        neutral_mask = neutral_mask.to(dtype=torch.bool)

    # Only compute for neutral arguments
    if not neutral_mask.any():
        zero_loss = torch.tensor(0.0, device=rho_before_b.device)
        return zero_loss, {"neutral_loss": zero_loss, "neutral_tv": torch.zeros(B, device=rho_before_b.device)}

    probs_before = stance_probs(rho_before_b)  # (B, K)
    probs_after = stance_probs(rho_after_b)    # (B, K)

    tv = total_variation(probs_before, probs_after, stance_mask)  # (B,)

    # Average only over neutral items
    neutral_tv = tv[neutral_mask]
    loss = neutral_tv.mean()

    return loss, {
        "neutral_loss": loss.detach(),
        "neutral_tv": tv.detach(),
    }


def order_loss(
    final_probs_a: Tensor,
    final_probs_b: Tensor,
    should_differ: Tensor,
    min_tv_gap: float | Tensor = 0.1,
    stance_mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    Order effect loss for pairs of sequences.

    Args:
        final_probs_a: Final probabilities for sequence A, shape (B, K).
        final_probs_b: Final probabilities for sequence B, shape (B, K).
        should_differ: Boolean, True if sequences should produce different outcomes.
        min_tv_gap: Minimum TV distance required when should_differ=True.
                   Can be a scalar float or a per-pair tensor of shape (B,).
        stance_mask: Optional boolean mask of valid stances, shape (B, K) or (K,).

    Returns:
        Tuple of (scalar_loss, parts_dict).
    """
    # Handle both (B, K) and (K,) inputs
    if final_probs_a.dim() == 1:
        final_probs_a = final_probs_a.unsqueeze(0)
        final_probs_b = final_probs_b.unsqueeze(0)
        was_batched = False
    else:
        was_batched = True

    B = final_probs_a.shape[0]

    if should_differ.dim() == 0:
        should_differ = should_differ.unsqueeze(0).expand(B)
    else:
        should_differ = should_differ.to(dtype=torch.bool)

    # Handle min_tv_gap as tensor or float
    if isinstance(min_tv_gap, Tensor):
        min_tv_gap_t = min_tv_gap.to(device=final_probs_a.device)
        if min_tv_gap_t.dim() == 0:
            min_tv_gap_t = min_tv_gap_t.expand(B)
    else:
        min_tv_gap_t = torch.tensor(min_tv_gap, device=final_probs_a.device).expand(B)

    tv = total_variation(final_probs_a, final_probs_b, stance_mask)  # (B,)

    # Hinge loss for should_differ: max(0, min_tv_gap - TV)
    # Direct TV penalty for should_not_differ
    loss_terms = torch.zeros(B, device=final_probs_a.device)

    diff_mask = should_differ
    same_mask = ~should_differ

    if diff_mask.any():
        loss_terms[diff_mask] = F.relu(min_tv_gap_t[diff_mask] - tv[diff_mask])
    if same_mask.any():
        loss_terms[same_mask] = tv[same_mask]

    loss = loss_terms.mean()

    return loss, {
        "order_loss": loss.detach(),
        "order_tv": tv.detach(),
        "order_should_differ": should_differ.float().detach(),
    }


def strength_reg(
    strengths: Tensor,
    l1_weight: float = 1e-3,
    collapse_penalty_weight: float = 0.1,
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    Regularization on strength parameters.

    Args:
        strengths: Strength values s, shape (B,) or (B, T) or ().
        l1_weight: Weight for L1 penalty on s.
        collapse_penalty_weight: Weight for penalty if s collapses to 0 everywhere.

    Returns:
        Tuple of (scalar_loss, parts_dict).
    """
    # Ensure 2D: (B, T)
    if strengths.dim() == 0:
        strengths = strengths.unsqueeze(0).unsqueeze(0)
    elif strengths.dim() == 1:
        strengths = strengths.unsqueeze(-1)

    B, T = strengths.shape

    # L1 penalty on strength
    l1_loss = strengths.abs().mean()

    # Collapse penalty: if mean strength is very low, penalize
    # We want to avoid the degenerate solution where the model ignores all arguments
    mean_strength = strengths.mean()
    collapse_penalty = torch.relu(0.05 - mean_strength)  # Penalize if mean < 0.05

    loss = l1_weight * l1_loss + collapse_penalty_weight * collapse_penalty

    return loss, {
        "strength_reg_loss": loss.detach(),
        "strength_l1": l1_loss.detach(),
        "strength_mean": mean_strength.detach(),
        "strength_collapse_penalty": collapse_penalty.detach(),
    }


def validity_loss(
    rho: Tensor,
    trace_weight: float = 1.0,
    psd_weight: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    Penalize trace drift and negative eigenvalues (health check).

    Should be ~0 by construction since apply_measurement maintains validity,
    but useful as a diagnostic.

    Args:
        rho: Density matrix, shape (B, K, K) or (K, K).
        trace_weight: Weight for trace deviation penalty.
        psd_weight: Weight for negative eigenvalue penalty.

    Returns:
        Tuple of (scalar_loss, parts_dict).
    """
    rho_b, was_batched = ensure_batch(rho, expected_dims=3)
    B, K, _ = rho_b.shape

    # Trace deviation
    traces = torch.diagonal(rho_b, dim1=-2, dim2=-1).sum(-1).real  # (B,)
    trace_dev = (traces - 1.0).abs().mean()

    # Negative eigenvalue penalty
    try:
        eigvals = torch.linalg.eigvalsh(rho_b)  # (B, K)
        min_eigvals = eigvals.min(dim=-1).values  # (B,)
        neg_eig_penalty = F.relu(-min_eigvals).mean()
    except RuntimeError:
        neg_eig_penalty = torch.tensor(1.0, device=rho_b.device)

    loss = trace_weight * trace_dev + psd_weight * neg_eig_penalty

    return loss, {
        "validity_loss": loss.detach(),
        "trace_dev": trace_dev.detach(),
        "neg_eig_penalty": neg_eig_penalty.detach(),
    }


# -----------------------------------------------------------------------------
# Training configuration
# -----------------------------------------------------------------------------

@dataclass
class TrainConfig:
    """Configuration for training the Reflective Reasoner."""

    # Optimizer
    lr: float = 3e-4
    weight_decay: float = 1e-2
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    # Training
    epochs: int = 50
    batch_size: int = 16
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Loss weights
    step_loss_weight: float = 1.0
    final_loss_weight: float = 2.0  # Higher weight on final prediction
    neutral_loss_weight: float = 1.0
    order_loss_weight: float = 1.0
    strength_reg_weight: float = 1.0
    validity_loss_weight: float = 0.1  # Small, just for monitoring
    born_floor_weight: float = 0.5  # Weight for Born probability floor penalty

    # Born probability floor
    born_floor: float = 0.05

    # Strength cap
    strength_cap: float = 0.9  # s = strength_cap * sigmoid(...)

    # Encoder initialization
    strength_init: float = 0.05  # Initial strength for encoder
    init_coherence: float = 0.0  # Initial coherence for belief state

    # Probability floor for KL (prevents infinite KL when target has mass on zero-prob stance)
    prob_floor: float = 1e-4

    # Strength regularization (Phase 2)
    strength_l1_weight: float = 0.0  # Additional L1 weight on strength (default OFF)

    # Order loss warmup (Phase 2)
    order_loss_warmup_epochs: int = 0  # Ramp order loss weight from 0 to 1 over this many epochs (0 = off)

    # Strength floor (Phase 2)
    strength_floor_epochs: int = 0  # Number of epochs to enforce strength floor (0 = off)
    strength_floor_value: float = 0.1  # Minimum mean strength during floor epochs

    # Logging
    checkpoint_dir: str = "runs/default"
    wandb: bool = False
    wandb_project: str = "reflective-reasoner"
    wandb_entity: str | None = None
    log_interval: int = 10
    log_every: int = 10  # Print epoch summary every N epochs (plus final)
    verbose: bool = False  # Print per-step logs

    # Early stopping
    patience: int = 10
    min_delta: float = 1e-4

    # Fair comparison mode (Phase 3): disable early stopping, best model reloading, and best model saving
    # When True: trains for all epochs, returns final epoch model, no best model checkpointing
    fair_comparison: bool = False

    # Baseline comparison
    run_baseline: bool = True

    # Order pair training
    pair_every_n_steps: int = 5  # Train on order pairs every N steps
    order_gap_target: float = 0.1  # Target TV gap for should_differ pairs

    def __post_init__(self):
        """Validate configuration."""
        if not 0 < self.strength_cap <= 1:
            raise ValueError(f"strength_cap must be in (0, 1], got {self.strength_cap}")
        if self.born_floor <= 0 or self.born_floor >= 1:
            raise ValueError(f"born_floor must be in (0, 1), got {self.born_floor}")
        if not 0 <= self.strength_init <= 1:
            raise ValueError(f"strength_init must be in [0, 1], got {self.strength_init}")
        if not 0 <= self.init_coherence <= 1:
            raise ValueError(f"init_coherence must be in [0, 1], got {self.init_coherence}")
        if self.prob_floor < 0 or self.prob_floor >= 1:
            raise ValueError(f"prob_floor must be in [0, 1), got {self.prob_floor}")
        if not 0 <= self.strength_l1_weight:
            raise ValueError(f"strength_l1_weight must be >= 0, got {self.strength_l1_weight}")
        if self.order_loss_warmup_epochs < 0:
            raise ValueError(f"order_loss_warmup_epochs must be >= 0, got {self.order_loss_warmup_epochs}")
        if self.strength_floor_epochs < 0:
            raise ValueError(f"strength_floor_epochs must be >= 0, got {self.strength_floor_epochs}")
        if not 0 <= self.strength_floor_value <= 1:
            raise ValueError(f"strength_floor_value must be in [0, 1], got {self.strength_floor_value}")

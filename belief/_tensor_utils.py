"""
Unified tensor utilities for the Reflective Reasoner.

This module consolidates batch handling and KL divergence utilities
to avoid duplication across train.py, losses.py, and state.py.
"""

from __future__ import annotations

import torch
from torch import Tensor

# -----------------------------------------------------------------------------
# Batch handling
# -----------------------------------------------------------------------------

def ensure_batch(t: Tensor, expected_dims: int = 2) -> tuple[Tensor, bool]:
    """
    Add batch dimension if input has fewer than expected_dims.

    Args:
        t: Input tensor.
        expected_dims: Expected number of dimensions (2 for (K, K) or (K,), 3 for (B, K, K) or (B, K)).

    Returns:
        Tuple of (batched_tensor, was_already_batched).
    """
    if t.dim() < expected_dims:
        # Add batch dimensions as needed
        for _ in range(expected_dims - t.dim()):
            t = t.unsqueeze(0)
        return t, False
    return t, True


def remove_batch(t: Tensor, was_batched: bool) -> Tensor:
    """Remove batch dimension if input was not originally batched."""
    return t if was_batched else t.squeeze(0)


# -----------------------------------------------------------------------------
# KL divergence utilities
# -----------------------------------------------------------------------------

def _kl_div(
    p: Tensor,
    q: Tensor,
    mask: Tensor | None = None,
    eps: float = 1e-8,
    prob_floor: float = 0.0,
) -> Tensor:
    """
    Compute KL(p || q) = sum(p * log(p / q)) with label smoothing and optional masking.

    Args:
        p: Target probabilities, shape (B, K) or (K,).
        q: Predicted probabilities, shape (B, K) or (K,).
        mask: Boolean mask of valid positions, shape (B, K) or (K,). If None, all positions valid.
        eps: Label smoothing epsilon.
        prob_floor: Minimum probability floor for q (added before renormalization).

    Returns:
        Scalar per batch item, shape (B,) or ().
    """
    p_b, was_batched = ensure_batch(p, expected_dims=2)
    q_b, _ = ensure_batch(q, expected_dims=2)

    if mask is not None:
        mask_b, _ = ensure_batch(mask, expected_dims=2)
        mask_f = mask_b.float()
    else:
        mask_f = torch.ones_like(p_b)

    # Number of valid stances per item
    k_valid = mask_f.sum(-1, keepdim=True).clamp(min=1)

    # Label smoothing: p_smooth = (1 - eps) * p + eps / k_valid
    p_smooth = ((1 - eps) * p_b + eps / k_valid) * mask_f

    # Apply probability floor to q before clamping
    if prob_floor > 0:
        q_b = q_b + prob_floor
        q_b = q_b / (1.0 + k_valid * prob_floor)

    # Clamp q for numerical stability
    q_b = torch.clamp(q_b, min=1e-12)

    # KL = sum(p_smooth * (log(p_smooth) - log(q))) over valid positions
    kl = (p_smooth * (p_smooth.clamp_min(1e-12).log() - q_b.log()) * mask_f).sum(-1)

    return remove_batch(kl, was_batched)


def masked_kl_div(
    p: Tensor,
    q: Tensor,
    mask: Tensor,
    eps: float = 0.02,
    prob_floor: float = 0.0,
) -> Tensor:
    """
    Compute KL(p || q) with label smoothing over valid (masked) positions.
    This is the main entry point for training/evaluation.

    Args:
        p: Target probabilities, shape (B, K) or (K,).
        q: Predicted probabilities, shape (B, K) or (K,).
        mask: Boolean mask of valid positions, shape (B, K) or (K,).
        eps: Label smoothing epsilon.
        prob_floor: Minimum probability floor for q.

    Returns:
        Scalar loss averaged over batch items.
    """
    return _kl_div(p, q, mask=mask, eps=eps, prob_floor=prob_floor).mean()


# -----------------------------------------------------------------------------
# Total variation distance
# -----------------------------------------------------------------------------

def total_variation(p: Tensor, q: Tensor, mask: Tensor | None = None) -> Tensor:
    """
    Compute Total Variation distance TV(p, q) = 0.5 * sum(|p - q|).

    Args:
        p: Probabilities, shape (B, K) or (K,).
        q: Probabilities, shape (B, K) or (K,).
        mask: Optional boolean mask of valid positions.

    Returns:
        Scalar per batch item, shape (B,) or ().
    """
    p_b, was_batched = ensure_batch(p, expected_dims=2)
    q_b, _ = ensure_batch(q, expected_dims=2)

    if mask is not None:
        mask_b, _ = ensure_batch(mask, expected_dims=2)
        mask_f = mask_b.float()
        diff = (p_b - q_b).abs() * mask_f
    else:
        diff = (p_b - q_b).abs()

    tv = 0.5 * diff.sum(-1)
    return remove_batch(tv, was_batched)


# -----------------------------------------------------------------------------
# Belief state utilities
# -----------------------------------------------------------------------------

def stance_probs_from_rho(rho: Tensor, mask: Tensor | None = None) -> Tensor:
    """
    Compute stance probabilities from density matrix.

    Args:
        rho: Density matrix, shape (B, K, K) or (K, K).
        mask: Optional boolean mask of valid stances, shape (B, K) or (K,).

    Returns:
        Probabilities, shape (B, K) or (K,).
    """
    from belief.state import stance_probs
    probs = stance_probs(rho)
    if mask is not None:
        mask_b, _ = ensure_batch(mask, expected_dims=2)
        probs = probs * mask_b.float()
        probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-12)
    return probs


def von_neumann_entropy(rho: Tensor) -> Tensor:
    """
    Compute von Neumann entropy S = -tr(rho log rho).

    Args:
        rho: Density matrix, shape (B, K, K) or (K, K).

    Returns:
        Entropy per batch item, shape (B,) or ().
    """
    from belief.state import von_neumann_entropy as _vn_entropy
    return _vn_entropy(rho)


def shannon_entropy(probs: Tensor, mask: Tensor | None = None) -> Tensor:
    """
    Compute Shannon entropy H = -sum(p log p).

    Args:
        probs: Probabilities, shape (B, K) or (K,).
        mask: Optional boolean mask of valid positions.

    Returns:
        Entropy per batch item, shape (B,) or ().
    """
    probs_b, was_batched = ensure_batch(probs, expected_dims=2)

    if mask is not None:
        mask_b, _ = ensure_batch(mask, expected_dims=2)
        mask_f = mask_b.float()
        # k_valid computed but unused; kept for reference
        _ = mask_f.sum(-1, keepdim=True).clamp(min=1)
        probs_masked = probs_b * mask_f
        probs_masked = probs_masked / probs_masked.sum(-1, keepdim=True).clamp_min(1e-12)
    else:
        probs_masked = probs_b

    probs_clamped = torch.clamp(probs_masked, min=1e-12)
    entropy = -(probs_clamped * probs_clamped.log()).sum(-1)

    return remove_batch(entropy, was_batched)


def normalized_shannon_entropy(probs: Tensor, mask: Tensor | None = None) -> Tensor:
    """
    Compute normalized Shannon entropy H / log(K_active).

    Args:
        probs: Probabilities, shape (B, K) or (K,).
        mask: Optional boolean mask of valid positions.

    Returns:
        Normalized entropy per batch item, shape (B,) or ().
    """
    entropy = shannon_entropy(probs, mask)
    probs_b, _ = ensure_batch(probs, expected_dims=2)
    if mask is not None:
        mask_b, _ = ensure_batch(mask, expected_dims=2)
        k_valid = mask_b.float().sum(-1).clamp(min=1)
    else:
        k_valid = torch.tensor(probs_b.shape[-1], device=probs_b.device, dtype=torch.float32)

    max_entropy = torch.log(k_valid)
    return entropy / max_entropy.clamp_min(1e-12)


def purity(rho: Tensor) -> Tensor:
    """
    Compute purity tr(rho^2).

    Args:
        rho: Density matrix, shape (B, K, K) or (K, K).

    Returns:
        Purity per batch item, shape (B,) or ().
    """
    rho_b, was_batched = ensure_batch(rho, expected_dims=3)
    rho_sq = rho_b @ rho_b
    pur = torch.diagonal(rho_sq, dim1=-2, dim2=-1).sum(-1).real
    return remove_batch(pur, was_batched)


def coherence_l1(rho: Tensor) -> Tensor:
    """
    Compute L1 coherence sum_{i!=j} |rho_ij|.

    Args:
        rho: Density matrix, shape (B, K, K) or (K, K).

    Returns:
        Coherence per batch item, shape (B,) or ().
    """
    from belief.state import coherence_l1 as _coherence_l1
    return _coherence_l1(rho)

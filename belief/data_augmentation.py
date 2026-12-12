"""
Data augmentation utilities for Reflective Reasoner.

Provides:
- Embedding mixup for regularization
- Sequence augmentation (reordering, noise injection)
- Label smoothing for KL divergence targets
"""

from __future__ import annotations

import random
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


def mixup_embeddings(
    embeddings: Tensor,
    alpha: float = 0.2,
    mixup_prob: float = 0.5,
) -> tuple[Tensor, Tensor, float]:
    """
    Apply mixup augmentation to embeddings.

    Mixup creates convex combinations of pairs of embeddings:
    mixed = lam * x_i + (1 - lam) * x_j

    Args:
        embeddings: Tensor of shape (B, D) or (B, N, D)
        alpha: Beta distribution parameter for lambda sampling (default 0.2)
        mixup_prob: Probability of applying mixup to each sample (default 0.5)

    Returns:
        Tuple of (mixed_embeddings, lambda_values, effective_alpha)
        - mixed_embeddings: Same shape as input
        - lambda_values: Shape (B,) for (B, D) or (B, N) for (B, N, D)
        - effective_alpha: The alpha used (0 if mixup not applied)
    """
    if alpha <= 0:
        # No mixup
        if embeddings.dim() == 2:
            B = embeddings.shape[0]
        elif embeddings.dim() == 3:
            B = embeddings.shape[0]
        else:
            raise ValueError(f"Expected 2D or 3D embeddings, got {embeddings.dim()}D")
        lam = torch.ones(B, device=embeddings.device)
        return embeddings, lam, 0.0

    if embeddings.dim() == 2:
        B, D = embeddings.shape
        # Sample lambda for each sample
        lam = torch.distributions.Beta(alpha, alpha).sample((B,)).to(embeddings.device)
        # Random permutation
        perm = torch.randperm(B, device=embeddings.device)
        # Mix
        mixed = lam.unsqueeze(-1) * embeddings + (1 - lam.unsqueeze(-1)) * embeddings[perm]
        return mixed, lam, alpha
    elif embeddings.dim() == 3:
        B, N, D = embeddings.shape
        # Apply same mixup across all N positions for each batch item
        lam = torch.distributions.Beta(alpha, alpha).sample((B,)).to(embeddings.device)
        perm = torch.randperm(B, device=embeddings.device)
        mixed = lam.view(B, 1, 1) * embeddings + (1 - lam.view(B, 1, 1)) * embeddings[perm]
        return mixed, lam, alpha
    else:
        raise ValueError(f"Expected 2D or 3D embeddings, got {embeddings.dim()}D")


def sequence_reorder(
    sequences: list[list[str]],
    reorder_prob: float = 0.3,
    max_swaps: int = 2,
) -> list[list[str]]:
    """
    Randomly reorder arguments within sequences for data augmentation.

    Args:
        sequences: List of sequences, each a list of argument IDs
        reorder_prob: Probability of reordering each sequence
        max_swaps: Maximum number of adjacent swaps to apply

    Returns:
        Augmented sequences
    """
    augmented = []
    for seq in sequences:
        if random.random() < reorder_prob:
            seq = seq.copy()
            num_swaps = random.randint(1, max_swaps)
            for _ in range(num_swaps):
                if len(seq) < 2:
                    break
                i = random.randint(0, len(seq) - 2)
                seq[i], seq[i + 1] = seq[i + 1], seq[i]
        augmented.append(seq)
    return augmented


def inject_embedding_noise(
    embeddings: Tensor,
    noise_std: float = 0.01,
    noise_prob: float = 0.5,
) -> Tensor:
    """
    Inject Gaussian noise into embeddings for regularization.

    Args:
        embeddings: Tensor of shape (..., D)
        noise_std: Standard deviation of noise
        noise_prob: Probability of adding noise to each embedding

    Returns:
        Noisy embeddings of same shape
    """
    if noise_std <= 0 or noise_prob <= 0:
        return embeddings

    mask = torch.rand(embeddings.shape[:-1], device=embeddings.device) < noise_prob
    noise = torch.randn_like(embeddings) * noise_std
    # Apply noise only where mask is True
    return embeddings + noise * mask.unsqueeze(-1)


def label_smooth_targets(
    targets: Tensor,
    epsilon: float = 0.1,
    dim: int = -1,
) -> Tensor:
    """
    Apply label smoothing to target probability distributions.

    Smooths targets towards uniform distribution:
    smoothed = (1 - epsilon) * targets + epsilon / K

    Args:
        targets: Target probabilities of shape (..., K), must sum to 1 along dim
        epsilon: Smoothing factor in [0, 1]
        dim: Dimension along which targets sum to 1

    Returns:
        Smoothed targets of same shape
    """
    if epsilon <= 0:
        return targets

    K = targets.shape[dim]
    uniform = torch.full_like(targets, 1.0 / K)
    return (1 - epsilon) * targets + epsilon * uniform


def stance_probs_to_soft_targets(
    probs: Tensor,
    temperature: float = 1.0,
    epsilon: float = 0.05,
) -> Tensor:
    """
    Convert stance probabilities to soft targets with temperature and label smoothing.

    Args:
        probs: Stance probabilities of shape (..., K)
        temperature: Temperature for sharpening/softening (1.0 = no change)
        epsilon: Label smoothing factor

    Returns:
        Soft targets of same shape
    """
    if temperature != 1.0:
        # Apply temperature scaling
        logits = torch.log(probs.clamp(min=1e-12)) / temperature
        probs = F.softmax(logits, dim=-1)

    if epsilon > 0:
        probs = label_smooth_targets(probs, epsilon=epsilon)

    return probs


def gradient_monitor(
    model: torch.nn.Module,
    log_interval: int = 100,
    clip_value: float | None = 1.0,
) -> dict[str, Any]:
    """
    Monitor gradient statistics during training.

    Args:
        model: The model to monitor
        log_interval: Steps between logging (not used here, for external use)
        clip_value: If not None, clip gradients to this max norm

    Returns:
        Dict with gradient statistics:
        - total_norm: Total gradient norm (after clipping if applied)
        - max_norm: Maximum parameter gradient norm
        - mean_norm: Mean parameter gradient norm
        - num_params_with_grad: Number of parameters with gradients
        - num_zero_grad: Number of parameters with zero gradients
        - grad_norm_per_layer: Dict of layer name -> gradient norm
        - clipped: Whether gradients were clipped
    """
    # First clip if needed
    clipped: bool = False
    if clip_value is not None:
        total_norm_before = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
        clipped = bool(total_norm_before > clip_value)

    stats: dict[str, Any] = {
        "total_norm": 0.0,
        "max_norm": 0.0,
        "mean_norm": 0.0,
        "num_params_with_grad": 0,
        "num_zero_grad": 0,
        "grad_norm_per_layer": {},
        "clipped": clipped,
    }

    norms = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            norm = param.grad.data.norm(2).item()
            if norm > 0:
                stats["num_params_with_grad"] += 1
                norms.append(norm)
                stats["grad_norm_per_layer"][name] = norm
            else:
                stats["num_zero_grad"] += 1

    if norms:
        stats["total_norm"] = sum(n**2 for n in norms) ** 0.5
        stats["max_norm"] = max(norms)
        stats["mean_norm"] = sum(norms) / len(norms)

    return stats


def curriculum_scheduler(
    epoch: int,
    total_epochs: int,
    start_difficulty: float = 0.1,
    end_difficulty: float = 1.0,
    schedule: str = "linear",
) -> float:
    """
    Compute curriculum learning difficulty factor.

    Args:
        epoch: Current epoch (0-indexed)
        total_epochs: Total number of epochs
        start_difficulty: Initial difficulty factor
        end_difficulty: Final difficulty factor
        schedule: "linear", "cosine", or "exp"

    Returns:
        Difficulty factor in [start_difficulty, end_difficulty]
    """
    if total_epochs <= 1:
        return end_difficulty

    progress = epoch / (total_epochs - 1)

    if schedule == "linear":
        factor = start_difficulty + (end_difficulty - start_difficulty) * progress
    elif schedule == "cosine":
        import math
        factor = start_difficulty + (end_difficulty - start_difficulty) * (1 - math.cos(progress * math.pi)) / 2
    elif schedule == "exp":
        factor = start_difficulty * (end_difficulty / start_difficulty) ** progress
    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    return factor


def augment_training_batch(
    arg_emb: Tensor,
    stance_embs: Tensor,
    stance_mask: Tensor,
    target_probs: Tensor | None = None,
    mixup_alpha: float = 0.2,
    noise_std: float = 0.01,
    label_smooth_eps: float = 0.05,
    curriculum_factor: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """
    Apply augmentations to a training batch.

    Args:
        arg_emb: Argument embeddings (B, D)
        stance_embs: Stance embeddings (B, K, D)
        stance_mask: Valid stance mask (B, K)
        target_probs: Optional target probabilities (B, K) or (B, T, K)
        mixup_alpha: Mixup alpha parameter
        noise_std: Embedding noise std
        label_smooth_eps: Label smoothing epsilon
        curriculum_factor: Curriculum difficulty (scales augmentation strength)

    Returns:
        Augmented (arg_emb, stance_embs, stance_mask, target_probs)
    """
    # Scale augmentation by curriculum factor
    effective_mixup_alpha = mixup_alpha * curriculum_factor
    effective_noise_std = noise_std * curriculum_factor
    effective_label_smooth = label_smooth_eps * curriculum_factor

    # Apply noise to embeddings
    arg_emb = inject_embedding_noise(arg_emb, noise_std=effective_noise_std)
    stance_embs = inject_embedding_noise(stance_embs, noise_std=effective_noise_std)

    # Apply mixup to argument embeddings
    if effective_mixup_alpha > 0:
        arg_emb, lam, _ = mixup_embeddings(arg_emb, alpha=effective_mixup_alpha)
        # Also mixup stance embeddings with same lambda
        B, K, D = stance_embs.shape
        perm = torch.randperm(B, device=stance_embs.device)
        stance_embs = lam.view(B, 1, 1) * stance_embs + (1 - lam.view(B, 1, 1)) * stance_embs[perm]

    # Apply label smoothing to targets
    if target_probs is not None and effective_label_smooth > 0:
        target_probs = label_smooth_targets(target_probs, epsilon=effective_label_smooth)

    return arg_emb, stance_embs, stance_mask, target_probs

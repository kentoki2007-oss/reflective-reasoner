"""
Shared belief input builder for train/inference parity.

This module provides a single source of truth for building belief state inputs
(rho_0, stance_embs, stance_mask) used by both BeliefDataset (training)
and BeliefTracker (inference/harness).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from belief.encoder import embed_texts
from belief.state import init_state


def build_belief_inputs(
    question: dict,
    encoder,  # ArgumentEncoder instance (for embed_dim, K_max)
    K_max: int = 5,
    init_coherence: float = 0.0,
    device: torch.device | str = "cpu",
    embed_cache_dir: str | None = None,
    prior: list[float] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Build belief inputs from a question dict.

    This is the SINGLE SOURCE OF TRUTH for creating initial belief state inputs.
    Both BeliefDataset.__getitem__ and BeliefTracker.reset must use this.

    Args:
        question: Question dict with keys "stances" (list of str)
        encoder: ArgumentEncoder instance (provides embed_dim, K_max)
        K_max: Maximum number of stances (3-5)
        init_coherence: Initial coherence for density matrix (0.0 = mixed, 1.0 = pure)
        device: Torch device
        embed_cache_dir: Optional cache directory for stance embeddings
        prior: Optional prior probabilities (overrides question["prior"] if provided)

    Returns:
        Tuple of (rho_0, stance_embs, stance_mask):
            - rho_0: (K_max, K_max) initial density matrix, complex64
            - stance_embs: (K_max, embed_dim) stance embeddings (padded)
            - stance_mask: (K_max,) boolean mask (True = valid stance)
    """
    device = torch.device(device)
    K = len(question["stances"])

    # Embed stance texts using the same embed_texts function as training
    stance_embs = embed_texts(
        question["stances"],
        model_name="all-MiniLM-L6-v2",
        cache_dir=embed_cache_dir,
        device=device,
    )  # (K, embed_dim)

    # Pad to K_max
    if K < K_max:
        pad_size = K_max - K
        pad_emb = torch.zeros(pad_size, stance_embs.shape[1], device=device, dtype=stance_embs.dtype)
        stance_embs = torch.cat([stance_embs, pad_emb], dim=0)

    # Stance mask (True = valid)
    stance_mask = torch.zeros(K_max, dtype=torch.bool, device=device)
    stance_mask[:K] = True

    # Prior probabilities - use provided prior or question["prior"]
    if prior is not None:
        prior_tensor = torch.tensor(prior, dtype=torch.float32, device=device)
    else:
        prior_tensor = torch.tensor(question["prior"], dtype=torch.float32, device=device)
    if K < K_max:
        prior_tensor = F.pad(prior_tensor, (0, K_max - K), value=0.0)

    # Initial state using init_state with the configured coherence
    rho_0 = init_state(K_max, prior=prior_tensor, coherence=init_coherence, device=device)  # (K_max, K_max)

    return rho_0, stance_embs, stance_mask


def build_stance_embeddings(
    stances: list[str],
    encoder,  # ArgumentEncoder instance
    K_max: int = 5,
    device: torch.device | str = "cpu",
    embed_cache_dir: str | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Build stance embeddings and mask from a list of stance texts.

    Used by BeliefTracker when it already has the stance texts from the question.

    Args:
        stances: List of stance description strings
        encoder: ArgumentEncoder instance (for embed_dim, K_max)
        K_max: Maximum number of stances
        device: Torch device
        embed_cache_dir: Optional cache directory

    Returns:
        Tuple of (stance_embs, stance_mask):
            - stance_embs: (K_max, embed_dim) padded stance embeddings
            - stance_mask: (K_max,) boolean mask
    """
    device = torch.device(device)
    K = len(stances)

    stance_embs = embed_texts(
        stances,
        model_name="all-MiniLM-L6-v2",
        cache_dir=embed_cache_dir,
        device=device,
    )

    if K < K_max:
        pad_size = K_max - K
        pad_emb = torch.zeros(pad_size, stance_embs.shape[1], device=device, dtype=stance_embs.dtype)
        stance_embs = torch.cat([stance_embs, pad_emb], dim=0)

    stance_mask = torch.zeros(K_max, dtype=torch.bool, device=device)
    stance_mask[:K] = True

    return stance_embs, stance_mask

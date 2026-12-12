"""
Quantum-inspired belief state module for Reflective Reasoner.

This module implements belief states as density matrices (rho) of shape (K, K) or (B, K, K),
where K is the number of stances (3 <= K <= 5). The density matrix is a complex Hermitian
positive semidefinite matrix with trace 1.

All functions support both single (K, K) and batched (B, K, K) inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from belief._tensor_utils import ensure_batch, remove_batch

# Type alias for density matrices
DensityMatrix = Tensor  # shape (K, K) or (B, K, K), dtype=torch.complex64


def init_state(
    K: int,
    prior: Tensor | list[float] | None = None,
    coherence: float = 0.0,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str | None = None,
) -> Tensor:
    """
    Initialize a belief state density matrix.

    Args:
        K: Number of stances (3 <= K <= 5).
        prior: Length-K probability vector. Defaults to uniform.
        coherence: Off-diagonal scaling in [0, 1].
            coherence=0 -> classical mixture (diagonal only).
            coherence=1 -> pure superposition state |psi><psi| with psi_i = sqrt(p_i).
        dtype: Data type (default torch.complex64).
        device: Torch device.

    Returns:
        Density matrix of shape (K, K) with rho = rho^dagger, rho >= 0, trace(rho) = 1.
    """
    if not 3 <= K <= 5:
        raise ValueError(f"K must be between 3 and 5, got {K}")

    if device is None:
        device = torch.device("cpu")

    if prior is None:
        prior = torch.ones(K, dtype=torch.float32, device=device) / K
    else:
        prior = torch.as_tensor(prior, dtype=torch.float32, device=device)
        if prior.shape != (K,):
            raise ValueError(f"prior must have shape ({K},), got {prior.shape}")
        if not torch.allclose(prior.sum(), torch.tensor(1.0, device=device)):
            prior = prior / prior.sum()

    # Diagonal elements are the prior probabilities
    rho = torch.diag(prior).to(dtype=dtype)

    # Add off-diagonal coherence terms: coherence * sqrt(p_i * p_j)
    if coherence > 0:
        sqrt_p = torch.sqrt(prior)
        # Outer product gives sqrt(p_i * p_j)
        off_diag = coherence * torch.outer(sqrt_p, sqrt_p)
        # Set diagonal to 0 (already set by prior)
        off_diag = off_diag - torch.diag(torch.diag(off_diag))
        rho = rho + off_diag.to(dtype=dtype)

    # Ensure trace is exactly 1 (numerical safety)
    trace = torch.trace(rho).real
    rho = rho / trace

    return rho


def pure_state(index: int, K: int, dtype: torch.dtype = torch.complex64, device: torch.device | str | None = None) -> Tensor:
    """
    Create a pure state density matrix |k><k|.

    Args:
        index: Stance index (0 <= index < K).
        K: Number of stances.
        dtype: Data type (default torch.complex64).
        device: Torch device.

    Returns:
        Density matrix of shape (K, K) with 1 at (index, index) and 0 elsewhere.
    """
    if device is None:
        device = torch.device("cpu")
    if not 0 <= index < K:
        raise ValueError(f"index must be in [0, {K}), got {index}")

    rho = torch.zeros((K, K), dtype=dtype, device=device)
    # Use real 1.0 for real dtypes, complex for complex dtypes
    if dtype.is_complex:
        rho[index, index] = 1.0 + 0j  # type: ignore[assignment]
    else:
        rho[index, index] = 1.0
    return rho


def is_valid(rho: Tensor, atol: float = 1e-5) -> Tensor:
    """
    Check if a density matrix is valid (Hermitian, trace=1, positive semidefinite).

    Args:
        rho: Density matrix of shape (K, K) or (B, K, K).
        atol: Absolute tolerance for eigenvalue check.

    Returns:
        Boolean tensor of shape () or (B,) indicating validity per batch item.
    """
    rho_b, was_batched = ensure_batch(rho, expected_dims=3)
    B, K, _ = rho_b.shape

    # Check Hermitian: rho == rho^dagger (per item)
    rho_dagger = rho_b.conj().transpose(-2, -1)
    is_hermitian = (rho_b - rho_dagger).abs().amax(dim=(-2, -1)) <= atol

    # Check trace == 1 (per item)
    traces = torch.diagonal(rho_b, dim1=-2, dim2=-1).sum(-1).real
    is_trace_one = (traces - 1).abs() <= atol

    # Check positive semidefinite: min eigenvalue >= -atol (per item)
    # Use eigh for Hermitian matrices
    try:
        eigvals = torch.linalg.eigvalsh(rho_b)
        min_eigvals = eigvals.min(dim=-1).values
        is_psd = min_eigvals >= -atol
    except RuntimeError:
        # If eigvalsh fails (e.g., non-Hermitian due to numerical error), not PSD
        is_psd = torch.zeros(B, dtype=torch.bool, device=rho.device)

    valid = is_hermitian & is_trace_one & is_psd

    return remove_batch(valid, was_batched)


def project_to_valid(rho: Tensor) -> Tensor:
    """
    Project a matrix to the nearest valid density matrix.

    Steps:
    1. Symmetrize: (rho + rho^dagger) / 2
    2. Eigenvalue decomposition
    3. Clip negative eigenvalues to 0
    4. Renormalize trace to 1

    Args:
        rho: Density matrix of shape (K, K) or (B, K, K).

    Returns:
        Valid density matrix of same shape.
    """
    rho_b, was_batched = ensure_batch(rho, expected_dims=3)
    B, K, _ = rho_b.shape

    # Step 1: Symmetrize
    rho_sym = (rho_b + rho_b.conj().transpose(-2, -1)) / 2

    # Step 2: Eigenvalue decomposition
    eigvals, eigvecs = torch.linalg.eigh(rho_sym)

    # Step 3: Clip negative eigenvalues to 0
    eigvals_clipped = torch.clamp(eigvals, min=0)

    # Step 4: Reconstruct and renormalize
    # rho = V @ diag(eigvals) @ V^dagger
    # eigvals_clipped is real, need to match eigvecs dtype (complex)
    eigvals_clipped = eigvals_clipped.to(dtype=eigvecs.dtype)
    rho_reconstructed = eigvecs @ torch.diag_embed(eigvals_clipped) @ eigvecs.conj().transpose(-2, -1)

    # Renormalize trace to 1
    traces = torch.diagonal(rho_reconstructed, dim1=-2, dim2=-1).sum(-1).real
    # Avoid division by zero
    traces = torch.clamp(traces, min=1e-12)
    rho_normalized = rho_reconstructed / traces.unsqueeze(-1).unsqueeze(-1)

    return remove_batch(rho_normalized, was_batched)


def apply_measurement(rho: Tensor, M: Tensor) -> tuple[Tensor, Tensor]:
    """
    Apply a measurement operator to the belief state.

    Implements the quantum update rule:
        rho' = M @ rho @ M^dagger / trace(M @ rho @ M^dagger)

    Also returns the Born probability (surprise) = trace(M @ rho @ M^dagger).

    Args:
        rho: Density matrix of shape (K, K) or (B, K, K).
        M: Measurement operator of shape (K, K), complex.

    Returns:
        Tuple of (updated_rho, born_prob).
        - updated_rho: Same shape as input rho.
        - born_prob: Scalar or tensor of shape (B,) with the Born probability.
    """
    rho_b, was_batched = ensure_batch(rho, expected_dims=3)
    B, K, _ = rho_b.shape

    # Ensure M has batch dimension for broadcasting
    if M.dim() == 2:
        M_b = M.unsqueeze(0).expand(B, -1, -1)
    else:
        M_b = M

    # Compute M @ rho @ M^dagger
    M_dagger = M_b.conj().transpose(-2, -1)
    M_rho = torch.matmul(M_b, rho_b)
    M_rho_Mdagger = torch.matmul(M_rho, M_dagger)

    # Born probability = trace(M @ rho @ M^dagger)
    born_prob = torch.diagonal(M_rho_Mdagger, dim1=-2, dim2=-1).sum(-1).real

    # Numerical safety: if born_prob < eps, return rho unchanged
    eps = 1e-8
    mask = born_prob < eps
    if mask.any():
        # For items where born_prob is too small, keep original rho and set prob to 0
        born_prob = torch.where(mask, torch.zeros_like(born_prob), born_prob)
        # We'll handle the rho update below

    # Normalize: rho' = M_rho_Mdagger / born_prob
    # Add eps to denominator for numerical stability
    denom = born_prob + eps
    rho_updated = M_rho_Mdagger / denom.unsqueeze(-1).unsqueeze(-1)

    # For items where born_prob was too small, keep original rho
    if mask.any():
        rho_updated = torch.where(
            mask.unsqueeze(-1).unsqueeze(-1),
            rho_b,
            rho_updated
        )

    return remove_batch(rho_updated, was_batched), remove_batch(born_prob, was_batched)


def stance_probs(rho: Tensor) -> Tensor:
    """
    Get stance probabilities from the diagonal of the density matrix.

    Args:
        rho: Density matrix of shape (K, K) or (B, K, K).

    Returns:
        Real tensor of shape (K,) or (B, K) with probabilities >= 0, summing to 1.
    """
    rho_b, was_batched = ensure_batch(rho, expected_dims=3)

    # Diagonal elements (real part)
    probs = torch.diagonal(rho_b, dim1=-2, dim2=-1).real

    # Clamp to >= 0 and renormalize
    probs = torch.clamp(probs, min=0)
    probs_sum = probs.sum(dim=-1, keepdim=True)
    probs_sum = torch.clamp(probs_sum, min=1e-12)
    probs = probs / probs_sum

    return remove_batch(probs, was_batched)


def von_neumann_entropy(rho: Tensor) -> Tensor:
    """
    Compute von Neumann entropy S = -tr(rho log rho).

    Uses eigvalsh for numerical stability. Eigenvalues are clamped at 1e-12
    before taking log. Natural logarithm is used.

    Args:
        rho: Density matrix of shape (K, K) or (B, K, K).

    Returns:
        Entropy scalar or tensor of shape (B,).
    """
    rho_b, was_batched = ensure_batch(rho, expected_dims=3)

    # Symmetrize first for numerical stability
    rho_sym = (rho_b + rho_b.conj().transpose(-2, -1)) / 2

    # Eigenvalues
    eigvals = torch.linalg.eigvalsh(rho_sym)

    # Clamp eigenvalues for numerical stability
    # Add jitter ONLY when gradients are required to avoid gradient blowup
    # with repeated eigenvalues
    if rho.requires_grad:
        eps = torch.finfo(eigvals.dtype).eps * 10
        eigvals = eigvals + eps
    eigvals = torch.clamp(eigvals, min=1e-12)

    # Entropy = -sum(lambda * log(lambda))
    entropy = -(eigvals * torch.log(eigvals)).sum(dim=-1)

    return remove_batch(entropy, was_batched)


def normalized_entropy(rho: Tensor) -> Tensor:
    """
    Compute normalized von Neumann entropy S / log(K).

    Range: [0, 1], where 0 = pure state, 1 = maximally mixed.

    Args:
        rho: Density matrix of shape (K, K) or (B, K, K).

    Returns:
        Normalized entropy scalar or tensor of shape (B,).
    """
    K = rho.shape[-1]
    entropy = von_neumann_entropy(rho)
    return entropy / torch.log(torch.tensor(float(K), device=rho.device, dtype=entropy.dtype))


def conflict(rho: Tensor) -> Tensor:
    """
    Compute classical conflict measure: 1 - max stance probability.

    Range: [0, 1 - 1/K]. Higher = more split between stances.

    Args:
        rho: Density matrix of shape (K, K) or (B, K, K).

    Returns:
        Conflict scalar or tensor of shape (B,).
    """
    probs = stance_probs(rho)
    max_prob = probs.max(dim=-1).values
    return 1.0 - max_prob


def coherence_l1(rho: Tensor) -> Tensor:
    """
    Compute L1 coherence: sum of absolute off-diagonal entries.

    Measures genuine superposition (quantum coherence).
    Range: [0, K-1] for a pure superposition state.

    Args:
        rho: Density matrix of shape (K, K) or (B, K, K).

    Returns:
        Coherence scalar or tensor of shape (B,).
    """
    rho_b, was_batched = ensure_batch(rho, expected_dims=3)

    # Sum of absolute values of all entries
    total_abs = rho_b.abs().sum(dim=(-2, -1))

    # Subtract diagonal (which is real and positive)
    diag_abs = torch.diagonal(rho_b, dim1=-2, dim2=-1).abs().sum(dim=-1)

    coherence = total_abs - diag_abs

    return remove_batch(coherence, was_batched)


@dataclass
class BeliefState:
    """
    A belief state with history tracking for the Reflective Reasoner.

    Attributes:
        question: The question or topic this belief is about.
        stances: List of K stance descriptions.
        rho: Density matrix of shape (K, K), dtype=torch.complex64.
        collapsed: Whether the belief has collapsed to a definite stance.
        collapsed_index: Index of the collapsed stance, if collapsed.
        history: List of update records, each a dict with keys:
            - label: Optional label for the update.
            - probs_before: Stance probabilities before update.
            - probs_after: Stance probabilities after update.
            - entropy_after: Normalized entropy (0-1) after update.
            - born_prob: Born probability (surprise) of the update.
    """
    question: str
    stances: list[str]
    rho: Tensor
    collapsed: bool = False
    collapsed_index: int | None = None
    history: list[dict] = field(default_factory=list)

    def __post_init__(self):
        """Validate the density matrix on creation."""
        if not isinstance(self.rho, Tensor):
            self.rho = torch.tensor(self.rho, dtype=torch.complex64)
        if self.rho.dim() != 2:
            raise ValueError(f"rho must be 2D (K, K), got shape {self.rho.shape}")
        K = len(self.stances)
        if self.rho.shape != (K, K):
            raise ValueError(f"rho shape {self.rho.shape} doesn't match stances count {K}")
        if not is_valid(self.rho).item():
            raise ValueError("Provided rho is not a valid density matrix (must be Hermitian, trace=1, positive semidefinite). Use project_to_valid() first if needed.")

    def update(self, M: Tensor, label: str | None = None) -> BeliefState:
        """
        Apply a measurement operator and record the update in history.

        Args:
            M: Measurement operator of shape (K, K).
            label: Optional label for this update.

        Returns:
            Self (for chaining).
        """
        probs_before = stance_probs(self.rho).tolist()
        rho_new, born_prob = apply_measurement(self.rho, M)
        self.rho = rho_new
        probs_after = stance_probs(self.rho).tolist()
        entropy_after = normalized_entropy(self.rho).item()

        self.history.append({
            "label": label,
            "probs_before": probs_before,
            "probs_after": probs_after,
            "entropy_after": entropy_after,
            "born_prob": born_prob.item() if born_prob.dim() == 0 else born_prob.tolist(),
            "type": "update",
        })

        return self

    def record_update(self, label: str, probs_before: list[float], probs_after: list[float], born_prob: float, entropy_after: float) -> BeliefState:
        """
        Record an update in history without applying a measurement.

        Useful when the measurement is applied externally (e.g., on padded K_max x K_max state)
        and we just want to track the K x K submatrix in history.
        """
        self.history.append({
            "label": label,
            "probs_before": probs_before,
            "probs_after": probs_after,
            "entropy_after": entropy_after,
            "born_prob": born_prob,
            "type": "update",
        })
        return self

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize to a JSON-safe dictionary.

        Returns:
            Dictionary with rho serialized as nested lists of [real, imag].
        """
        def complex_to_list(z: complex) -> list[float]:
            return [z.real, z.imag]

        def tensor_to_list(t: Tensor) -> list:
            if t.dim() == 0:
                return complex_to_list(complex(t.item()))
            return [[complex_to_list(complex(x)) for x in row] for row in t.tolist()]

        return {
            "question": self.question,
            "stances": self.stances,
            "rho": tensor_to_list(self.rho),
            "collapsed": self.collapsed,
            "collapsed_index": self.collapsed_index,
            "history": self.history,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BeliefState:
        """
        Deserialize from a dictionary produced by to_dict().

        Args:
            data: Dictionary with rho as nested lists of [real, imag].

        Returns:
            BeliefState instance.
        """
        def list_to_complex(lst: list[float]) -> complex:
            return complex(lst[0], lst[1])

        def list_to_tensor(lst: list) -> Tensor:
            if isinstance(lst[0], list):
                # 2D matrix
                return torch.tensor(
                    [[list_to_complex(x) for x in row] for row in lst],
                    dtype=torch.complex64
                )
            else:
                # 1D (shouldn't happen for rho)
                return torch.tensor([list_to_complex(x) for x in lst], dtype=torch.complex64)

        rho = list_to_tensor(data["rho"])
        # Project to valid in case of drift from serialization
        rho = project_to_valid(rho)
        return cls(
            question=data["question"],
            stances=data["stances"],
            rho=rho,
            collapsed=data.get("collapsed", False),
            collapsed_index=data.get("collapsed_index"),
            history=data.get("history", []),
        )

"""
Argument encoder module for Reflective Reasoner.

Maps an argument embedding and stance embeddings to a measurement operator M (K x K, complex)
that updates the belief state. Two modes are supported:
- "soft_projector" (default, stable): M = (1 - s) * I + s * |v><v|, where v is a complex
  direction vector and s in (0,1) is a strength parameter.
- "full_psd" (ablation): M = U diag(sqrt(lambda/(1+lambda))) U^dagger from a predicted
  complex matrix B (K x r), less stable but more expressive.

All functions support batching: inputs can be (B, ...) and outputs (B, K, K).
"""

from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

from belief.state import apply_measurement, init_state, stance_probs

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class ResidualMLP(nn.Module):
    """MLP with residual connections for better gradient flow."""

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        out_dim: int,
        num_layers: int = 3,
        dropout: float = 0.1,
        activation: type[nn.Module] = nn.GELU,
        bias_last: bool = True,
        output_activation: nn.Module | None = None,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.activations = nn.ModuleList()
        self.output_activation = output_activation

        dims = [in_dim] + [hidden] * (num_layers - 1) + [out_dim]

        for i in range(len(dims) - 1):
            is_last = (i == len(dims) - 2)
            is_second_to_last = (i == len(dims) - 3)
            # Second-to-last layer (last hidden) gets bias; last layer gets bias if bias_last=True
            layer_bias = is_second_to_last or (is_last and bias_last)
            self.layers.append(nn.Linear(dims[i], dims[i + 1], bias=layer_bias))
            if i < len(dims) - 2:
                self.norms.append(nn.LayerNorm(dims[i + 1]))
                self.dropouts.append(nn.Dropout(dropout))
                self.activations.append(activation())

    def forward(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            residual = x if x.shape[-1] == layer.out_features else None
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.norms[i](x)
                x = self.activations[i](x)
                x = self.dropouts[i](x)
                if residual is not None:
                    x = x + residual  # Residual connection
        if self.output_activation is not None:
            x = self.output_activation(x)
        return x


class CrossAttention(nn.Module):
    """Cross-attention from query to key/value for stance-argument interaction."""

    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        query: Tensor,      # (B, K_q, embed_dim) - e.g., stance embeddings
        key: Tensor,        # (B, K_kv, embed_dim) - e.g., argument embeddings
        value: Tensor,      # (B, K_kv, embed_dim)
        mask: Tensor | None = None,  # (B, K_kv) or (B, K_q, K_kv)
    ) -> Tensor:
        B, K_q, _ = query.shape
        B, K_kv, _ = key.shape

        q = self.q_proj(query).view(B, K_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, K_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, K_kv, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(1)  # (B, 1, 1, K_kv)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)  # (B, 1, K_q, K_kv)
            attn_scores = attn_scores.masked_fill(~mask, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, K_q, self.embed_dim)
        out = self.out_proj(out)
        return out  # type: ignore[no-any-return]


class ArgumentEncoder(nn.Module):
    """
    Neural module that maps (argument embedding, stance embeddings) -> measurement operator M.

    The encoder produces a valid measurement operator M of shape (B, K, K) with
    dtype=torch.complex64 that satisfies:
    - M is Hermitian (M = M^dagger)
    - Eigenvalues in (0, 1] (strictly positive, bounded by 1)
    - When s ~ 0.05 (initialization), M is close to identity for stable early training.

    Two modes:
    - "soft_projector" (default): M = (1 - s) * I + s * |v><v|
      This is always a legal measurement operator because:
      * |v><v| is a rank-1 projector (eigenvalues 1 and 0)
      * M is a convex combination of I (eigenvalues 1) and |v><v| (eigenvalues 1, 0)
      * Eigenvalues of M: 1 along v, and (1 - s) in orthogonal subspace
      * Since s in (0, 1), all eigenvalues in (0, 1]
    - "full_psd": M = U diag(e) U^dagger where e_i = lambda_i / (1 + lambda_i) in [0, 1)
      Less stable due to eigendecomposition gradients.

    NOTE on dropout: With dropout enabled, the same argument gets a different M on each
    forward pass. For order-effect losses (module 4), compute M once per argument per step
    and reuse it for both orders (i.e., call encoder in eval mode or use a fixed generator).
    """

    def __init__(
        self,
        embed_dim: int,
        K_max: int = 5,
        hidden: int = 256,
        mode: str = "soft_projector",
        complex_dtype: torch.dtype = torch.complex64,
        dropout: float = 0.1,
        strength_init: float = 0.05,
        use_attention: bool = True,  # Phase 4: Enable cross-attention
        num_attention_heads: int = 4,  # Phase 4: Number of attention heads
    ) -> None:
        """
        Initialize the ArgumentEncoder.

        Args:
            embed_dim: Dimension of argument and stance embeddings (e.g., 384 from
                sentence-transformers all-MiniLM-L6-v2).
            K_max: Maximum number of stances (3 <= K_max <= 5). Questions with fewer
                stances use stance_mask to ignore extra positions.
            hidden: Hidden layer size for MLPs.
            mode: "soft_projector" (stable, default) or "full_psd" (ablation).
            complex_dtype: Complex dtype for outputs (default torch.complex64).
            dropout: Dropout probability for MLP layers.
            strength_init: Initial strength value (default 0.05). Controls how close
                the initial measurement operator is to identity.
            use_attention: Enable cross-attention between argument and stances (Phase 4).
            num_attention_heads: Number of attention heads for cross-attention (Phase 4).
        """
        super().__init__()

        if not 3 <= K_max <= 5:
            raise ValueError(f"K_max must be between 3 and 5, got {K_max}")
        if mode not in ("soft_projector", "full_psd"):
            raise ValueError(f"mode must be 'soft_projector' or 'full_psd', got {mode}")

        self.embed_dim = embed_dim
        self.K_max = K_max
        self.hidden = hidden
        self.mode = mode
        self.complex_dtype = complex_dtype
        self.dropout = dropout
        self.strength_init = strength_init
        self.use_attention = use_attention

        # Cross-attention from stances to argument (Phase 4)
        if use_attention:
            self.cross_attn = CrossAttention(embed_dim, num_heads=num_attention_heads, dropout=dropout)
            self.attn_norm = nn.LayerNorm(embed_dim)

        # Shared MLP for stance relevance logits (r_k)
        # Input: [arg_emb ; stance_emb_k ; arg_emb * stance_emb_k] -> 3 * embed_dim
        # Last layer has no bias because softmax is invariant to constant shifts
        self.relevance_mlp = ResidualMLP(
            in_dim=3 * embed_dim,
            hidden=hidden,
            out_dim=1,
            num_layers=3,
            dropout=dropout,
            bias_last=False,
        )

        # Strength head: operates on pooled representation
        # Pooled = mean over stances of [arg_emb ; stance_emb_k ; arg_emb * stance_emb_k]
        self.strength_head = ResidualMLP(
            in_dim=3 * embed_dim,
            hidden=hidden,
            out_dim=1,
            num_layers=3,
            dropout=dropout,
            output_activation=nn.Sigmoid(),
        )

        # Mode-specific heads
        if mode == "soft_projector":
            # Complex direction vector heads: real and imag parts per stance
            # These produce the components of the complex direction vector v
            self.dir_real_head = ResidualMLP(
                in_dim=3 * embed_dim,
                hidden=hidden,
                out_dim=1,
                num_layers=3,
                dropout=dropout,
            )
            self.dir_imag_head = ResidualMLP(
                in_dim=3 * embed_dim,
                hidden=hidden,
                out_dim=1,
                num_layers=3,
                dropout=dropout,
            )
        elif mode == "full_psd":
            # For full_psd mode: predict complex B matrix of shape (K, r) with r=2
            self.r = 2  # Rank of B
            # Predict real and imag parts of B separately
            self.B_real_head = ResidualMLP(
                in_dim=3 * embed_dim,
                hidden=hidden,
                out_dim=self.r,
                num_layers=3,
                dropout=dropout,
            )
            self.B_imag_head = ResidualMLP(
                in_dim=3 * embed_dim,
                hidden=hidden,
                out_dim=self.r,
                num_layers=3,
                dropout=dropout,
            )

        # Initialize weights so that at start: s ~ 0.05, v is random unit norm
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights for stable early training (strength ~ 0.05)."""
        # Initialize strength head bias to produce s ~ strength_init after sigmoid
        # sigmoid(x) = strength_init => x = log(strength_init / (1 - strength_init))
        # Also zero the weight so initial s is near strength_init for all inputs, not input-dependent
        strength_bias = math.log(self.strength_init / (1 - self.strength_init))
        with torch.no_grad():
            # Find the last Linear layer in strength_head
            for m in self.strength_head.modules():
                if isinstance(m, nn.Linear):
                    last_linear = m
            if last_linear is not None:
                last_linear.bias.fill_(strength_bias)
                last_linear.weight.mul_(0.1)

        # Initialize relevance heads with small weights (logits near 0)
        heads_to_init = [self.relevance_mlp]
        if self.mode == "soft_projector":
            heads_to_init.extend([self.dir_real_head, self.dir_imag_head])
        elif self.mode == "full_psd":
            heads_to_init.extend([self.B_real_head, self.B_imag_head])

        for head in heads_to_init:
            for m in head.modules():
                if isinstance(m, nn.Linear):
                    # Use smaller gain for better stability with residual connections
                    nn.init.xavier_uniform_(m.weight, gain=0.05)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        # Initialize cross-attention with small weights
        if self.use_attention:
            with torch.no_grad():
                for m in self.cross_attn.modules():
                    if isinstance(m, nn.Linear):
                        # Use larger gain for attention to allow learning
                        nn.init.xavier_uniform_(m.weight, gain=0.1)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)

    def _build_stance_features(
        self,
        arg_emb: Tensor,
        stance_embs: Tensor,
    ) -> Tensor:
        """
        Build per-stance feature vectors: [arg_emb ; stance_emb_k ; arg_emb * stance_emb_k].

        Args:
            arg_emb: Argument embeddings of shape (B, embed_dim).
            stance_embs: Stance embeddings of shape (B, K, embed_dim).

        Returns:
            Features of shape (B, K, 3 * embed_dim).
        """
        B, K, _ = stance_embs.shape
        # Expand arg_emb to (B, K, embed_dim) for element-wise operations
        arg_expanded = arg_emb.unsqueeze(1).expand(B, K, self.embed_dim)

        # Element-wise product
        product = arg_expanded * stance_embs

        # Concatenate: [arg, stance, arg*stance]
        features = torch.cat([arg_expanded, stance_embs, product], dim=-1)
        return features  # (B, K, 3 * embed_dim)

    def _pooled_features(self, features: Tensor, stance_mask: Tensor | None) -> Tensor:
        """
        Pool per-stance features to a single vector per sample.

        Uses mean over valid (unmasked) stances.

        Args:
            features: Per-stance features of shape (B, K, 3 * embed_dim).
            stance_mask: Boolean mask of shape (B, K), True = valid stance.

        Returns:
            Pooled features of shape (B, 3 * embed_dim).
        """
        if stance_mask is None:
            return features.mean(dim=1)  # (B, 3 * embed_dim)

        # Masked mean: zero out invalid stances, sum, divide by count
        mask_float = stance_mask.unsqueeze(-1).to(features.dtype)  # (B, K, 1)
        masked_features = features * mask_float
        count = mask_float.sum(dim=1).clamp(min=1.0)  # (B, 1), avoid div by zero
        pooled = masked_features.sum(dim=1) / count  # (B, 3 * embed_dim)
        return pooled

    def forward(
        self,
        arg_emb: Tensor,
        stance_embs: Tensor,
        stance_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Compute measurement operator M from argument and stance embeddings.

        Args:
            arg_emb: Argument embeddings, shape (B, embed_dim) or (embed_dim,).
            stance_embs: Stance embeddings, shape (B, K, embed_dim) or (K, embed_dim).
            stance_mask: Boolean mask for valid stances, shape (B, K) or (K,).
                True = valid stance, False = masked (ignored). If None, all K stances valid.

        Returns:
            Tuple of:
            - M: Measurement operator of shape (B, K, K), dtype=complex_dtype.
              Hermitian with eigenvalues in (0, 1].
            - diagnostics: Dict with keys:
                - "strength": s of shape (B,) or () in (0, 1).
                - "direction": v of shape (B, K) or (K,), complex, unit norm (on valid stances).
        """
        # Handle unbatched inputs
        was_unbatched = arg_emb.dim() == 1
        if was_unbatched:
            arg_emb = arg_emb.unsqueeze(0)  # (1, embed_dim)
            stance_embs = stance_embs.unsqueeze(0)  # (1, K, embed_dim)
            if stance_mask is not None:
                stance_mask = stance_mask.unsqueeze(0)  # (1, K)

        B, K, _ = stance_embs.shape
        device = arg_emb.device

        # Cross-attention: stances attend to argument (Phase 4)
        if self.use_attention:
            # Query: stances, Key/Value: argument (expanded to K)
            arg_expanded = arg_emb.unsqueeze(1).expand(B, K, self.embed_dim)
            attn_out = self.cross_attn(
                query=stance_embs,  # (B, K, embed_dim)
                key=arg_expanded,   # (B, K, embed_dim)
                value=arg_expanded, # (B, K, embed_dim)
                mask=stance_mask,
            )
            # Residual connection + layer norm
            stance_embs = self.attn_norm(stance_embs + attn_out)

        # Build per-stance features
        features = self._build_stance_features(arg_emb, stance_embs)  # (B, K, 3*embed_dim)

        # Compute relevance logits r_k for each stance
        r_logits = self.relevance_mlp(features).squeeze(-1)  # (B, K)

        # Mask padded stances with -inf so they don't participate in softmax
        # This ensures valid-stance weights don't shrink depending on padding amount
        if stance_mask is not None:
            r_logits = r_logits.masked_fill(~stance_mask, float("-inf"))

        if self.mode == "soft_projector":
            return self._forward_soft_projector(
                features, r_logits, stance_mask, B, K, device, was_unbatched
            )
        else:
            return self._forward_full_psd(
                features, r_logits, stance_mask, B, K, device, was_unbatched
            )

    def _forward_soft_projector(
        self,
        features: Tensor,
        r_logits: Tensor,
        stance_mask: Tensor | None,
        B: int,
        K: int,
        device: torch.device,
        was_unbatched: bool,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Soft projector mode: M = (1 - s) * I + s * |v><v|.

        Args:
            features: (B, K, 3*embed_dim)
            r_logits: (B, K) relevance logits (not directly used for v, but available)
            stance_mask: (B, K) or None
            B, K: Batch and stance dimensions
            device: Torch device
            was_unbatched: Whether input was unbatched

        Returns:
            M (B, K, K) complex, diagnostics dict.
        """
        # Direction vector v: complex, from real and imag heads
        v_real = self.dir_real_head(features).squeeze(-1)  # (B, K)
        v_imag = self.dir_imag_head(features).squeeze(-1)  # (B, K)
        v = torch.complex(v_real, v_imag)  # (B, K)

        # Use relevance logits r_k as weights for the direction vector components
        # This ensures relevance_mlp gets gradients
        relevance_weights = torch.softmax(r_logits, dim=-1)  # (B, K), sum to 1
        v = v * relevance_weights  # Weight the direction components

        # Apply stance mask: zero out invalid stances
        if stance_mask is not None:
            mask_float = stance_mask.to(v_real.dtype)  # Use real dtype, not complex
            v = v * mask_float

        # Normalize v to unit norm on valid stances
        # Compute norm per batch item over valid stances only
        if stance_mask is not None:
            # Sum of |v_k|^2 over valid stances (real tensor)
            v_abs_sq = v.abs() ** 2  # (B, K), real
            v_norm_sq = (v_abs_sq * stance_mask.to(v_abs_sq.dtype)).sum(dim=-1, keepdim=True)
            v_norm = torch.sqrt(v_norm_sq.clamp(min=1e-12))
        else:
            v_norm = v.abs().norm(dim=-1, keepdim=True).clamp(min=1e-12)

        v = v / v_norm  # (B, K), unit norm on active subspace

        # Strength s from pooled features
        pooled = self._pooled_features(features, stance_mask)  # (B, 3*embed_dim)
        s = self.strength_head(pooled).squeeze(-1)  # (B,) in (0, 1)

        # Build M = (1 - s) * I + s * |v><v|
        # I is (K, K) identity, broadcast to (B, K, K)
        I = torch.eye(K, dtype=self.complex_dtype, device=device).unsqueeze(0).expand(B, -1, -1)

        # |v><v|: outer product for each batch item
        # v is (B, K), v^H is (B, K) -> outer gives (B, K, K)
        v_outer = torch.einsum("bi,bj->bij", v, v.conj())  # (B, K, K)

        # M = (1 - s) * I + s * |v><v|
        # s is (B,), broadcast to (B, 1, 1)
        s_b = s.unsqueeze(-1).unsqueeze(-1)
        M = (1 - s_b) * I + s_b * v_outer

        # For masked stances: zero out rows and columns to ensure zero probability flow.
        # We keep a tiny diagonal (eps) to maintain positive definiteness.
        # NOTE: Masked stances end at ~eps (1e-4) probability, not exactly 0.
        # They are exactly 0 only if the starting rho has zero mass on padded slots.
        # The dataset code in module 4 must set the prior to 0 on padded slots.
        if stance_mask is not None:
            eps = 1e-4
            mask_active = stance_mask.to(M.dtype)  # (B, K), 1 for active, 0 for masked
            # Zero out rows: M[b, i, :] = 0 for masked i
            # Zero out cols: M[b, :, j] = 0 for masked j
            # Set diagonal to eps for masked stances
            # We can do this efficiently with broadcasting
            mask_active_row = mask_active.unsqueeze(-1)  # (B, K, 1)
            mask_active_col = mask_active.unsqueeze(-2)  # (B, 1, K)
            # Zero out rows and cols for masked stances
            M = M * mask_active_row * mask_active_col
            # Add eps to diagonal for masked stances
            mask_inactive = (~stance_mask).to(M.dtype)  # (B, K)
            M = M + eps * torch.diag_embed(mask_inactive)

        # Re-normalize M to ensure eigenvalues <= 1 (the masking may have reduced them)
        # Actually, apply_measurement handles renormalization, so this is not strictly needed.
        # But we should ensure M is still a valid operator (eigenvalues in (0, 1]).

        # Squeeze batch dimension if input was unbatched
        if was_unbatched:
            M = M.squeeze(0)

        diagnostics = {
            "strength": s if not was_unbatched else s.squeeze(0),
            "direction": v if not was_unbatched else v.squeeze(0),
        }

        return M, diagnostics

    def _forward_full_psd(
        self,
        features: Tensor,
        r_logits: Tensor,
        stance_mask: Tensor | None,
        B: int,
        K: int,
        device: torch.device,
        was_unbatched: bool,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Full PSD mode (ablation): M = U diag(sqrt(e)) U^dagger where e_i = lambda_i/(1+lambda_i).

        Predict complex B matrix (K x r), form H = B B^dagger, eigendecompose,
        map eigenvalues lambda -> lambda/(1+lambda) in [0, 1), then M = U diag(sqrt(e)) U^dagger.

        Args:
            features: (B, K, 3*embed_dim)
            r_logits: (B, K) relevance logits (not used directly)
            stance_mask: (B, K) or None
            B, K: Batch and stance dimensions
            device: Torch device
            was_unbatched: Whether input was unbatched

        Returns:
            M (B, K, K) complex, diagnostics dict.
        """
        # Predict real and imag parts of B for each stance
        B_real = self.B_real_head(features)  # (B, K, r)
        B_imag = self.B_imag_head(features)  # (B, K, r)
        B_complex = torch.complex(B_real, B_imag)  # (B, K, r)

        # Use relevance logits to weight B_complex rows
        # This ensures relevance_mlp gets gradients
        relevance_weights = torch.softmax(r_logits, dim=-1)  # (B, K)
        B_complex = B_complex * relevance_weights.unsqueeze(-1)  # (B, K, r)

        # Apply stance mask
        if stance_mask is not None:
            mask_float = stance_mask.unsqueeze(-1).to(B_complex.dtype)
            B_complex = B_complex * mask_float

        # H = B @ B^dagger  -> (B, K, K)
        B_dagger = B_complex.conj().transpose(-2, -1)  # (B, r, K)
        H = torch.matmul(B_complex, B_dagger)  # (B, K, K)

        # H is Hermitian PSD by construction
        # Eigendecomposition: H = U @ diag(lambda) @ U^dagger
        try:
            eigvals, eigvecs = torch.linalg.eigh(H)  # eigvals: (B, K), eigvecs: (B, K, K)
        except RuntimeError:
            # Fallback: add jitter and retry
            jitter = 1e-6 * torch.eye(K, dtype=H.dtype, device=device).unsqueeze(0).expand(B, -1, -1)
            eigvals, eigvecs = torch.linalg.eigh(H + jitter)

        # Eigenvalues are real and >= 0 (PSD). Map: lambda -> lambda / (1 + lambda) in [0, 1)
        eigvals_mapped = eigvals / (1 + eigvals)  # (B, K), in [0, 1)

        # Add small jitter to eigenvalues for gradient stability when eigenvalues are close
        # (only if requires_grad, to avoid changing inference behavior)
        if eigvals.requires_grad:
            eigvals_mapped = eigvals_mapped + torch.finfo(eigvals.dtype).eps * 10

        # M = U @ diag(sqrt(eigvals_mapped)) @ U^dagger
        sqrt_eigvals = torch.sqrt(eigvals_mapped.clamp(min=0))
        sqrt_diag = torch.diag_embed(sqrt_eigvals.to(dtype=eigvecs.dtype))  # (B, K, K)
        M_psd = eigvecs @ sqrt_diag @ eigvecs.conj().transpose(-2, -1)  # (B, K, K)

        # Blend with identity using strength from strength_head
        # This ensures strength_head gets gradients in full_psd mode
        pooled = self._pooled_features(features, stance_mask)  # (B, 3*embed_dim)
        s = self.strength_head(pooled).squeeze(-1)  # (B,) in (0, 1)

        I = torch.eye(K, dtype=self.complex_dtype, device=device).unsqueeze(0).expand(B, -1, -1)
        s_b = s.unsqueeze(-1).unsqueeze(-1)
        M = (1 - s_b) * I + s_b * M_psd

        # For masked stances: zero out rows and columns to ensure zero probability flow.
        # NOTE: Masked stances end at ~eps (1e-4) probability, not exactly 0.
        # They are exactly 0 only if the starting rho has zero mass on padded slots.
        # The dataset code in module 4 must set the prior to 0 on padded slots.
        if stance_mask is not None:
            eps = 1e-4
            mask_active = stance_mask.to(M.dtype)  # (B, K), 1 for active, 0 for masked
            mask_active_row = mask_active.unsqueeze(-1)  # (B, K, 1)
            mask_active_col = mask_active.unsqueeze(-2)  # (B, 1, K)
            M = M * mask_active_row * mask_active_col
            mask_inactive = (~stance_mask).to(M.dtype)  # (B, K)
            M = M + eps * torch.diag_embed(mask_inactive)

        # For diagnostics, use strength from strength_head and principal eigenvector
        _, max_idx = eigvals_mapped.max(dim=-1)  # (B,)
        # eigvecs has shape (B, K, K) where columns are eigenvectors
        # Gather along dimension 2 (the eigenvector index dimension)
        v = torch.gather(
            eigvecs,
            2,
            max_idx.view(B, 1, 1).expand(B, K, 1)
        ).squeeze(2)  # (B, K)

        # Normalize
        v_norm = v.abs().norm(dim=-1, keepdim=True).clamp(min=1e-12)
        v = v / v_norm

        # Squeeze batch dimension if input was unbatched
        if was_unbatched:
            M = M.squeeze(0)

        diagnostics = {
            "strength": s if not was_unbatched else s.squeeze(0),
            "direction": v if not was_unbatched else v.squeeze(0),
        }

        return M, diagnostics

    def explain(
        self,
        arg_emb: Tensor,
        stance_embs: Tensor,
        stance_names: list[str],
        stance_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        """
        Return a human-readable explanation of the encoder's output.

        Args:
            arg_emb: Argument embedding, shape (embed_dim,) or (1, embed_dim).
            stance_embs: Stance embeddings, shape (K, embed_dim) or (1, K, embed_dim).
            stance_names: List of K stance description strings.
            stance_mask: Optional boolean mask of shape (K,) or (1, K).

        Returns:
            Dict with keys:
                - "strength": float in (0, 1), how much the argument focuses the belief.
                - "supported_stance": Name of stance with highest |v_k|^2.
                - "support_prob": |v_k|^2 for the supported stance (sums to 1 over valid stances).
                - "phases": Dict mapping stance_name -> phase in radians (for valid stances).
                - "stance_weights": Dict mapping stance_name -> |v_k|^2.
        """
        # Save training mode and restore after to avoid silently turning off dropout
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                M, diag = self.forward(arg_emb, stance_embs, stance_mask)

            # Get direction and strength (handle unbatched)
            v = diag["direction"]
            s = diag["strength"]

            if v.dim() == 1:
                # Unbatched
                v = v.unsqueeze(0)
                s = s.unsqueeze(0)

            v = v[0]  # (K,)
            s_val = float(s[0].item())

            # |v_k|^2 gives probability weight per stance
            weights = (v.abs() ** 2).cpu().numpy()  # (K,)

            # Apply mask if provided
            if stance_mask is not None:
                mask = stance_mask.cpu().numpy()
                if mask.ndim == 2:
                    mask = mask[0]
                weights = weights * mask
                # Renormalize
                total = weights.sum()
                if total > 0:
                    weights = weights / total

            # Find most supported stance
            supported_idx = int(torch.argmax(torch.as_tensor(weights)))  # type: ignore[no-any-return]
            supported_stance = stance_names[supported_idx] if supported_idx < len(stance_names) else f"stance_{supported_idx}"
            support_prob = float(weights[supported_idx])

            # Phases (arguments of complex v_k)
            phases = {}
            stance_weights = {}
            for i, name in enumerate(stance_names):
                if i < len(v):
                    # Use the processed mask (1D) - renamed from is_valid to avoid shadowing
                    is_active = mask[i] if stance_mask is not None else True
                    if is_active:
                        phase = float(torch.angle(v[i]).item())
                        phases[name] = phase
                        stance_weights[name] = float(weights[i])
                    else:
                        phases[name] = 0.0
                        stance_weights[name] = 0.0

            return {
                "strength": s_val,
                "supported_stance": supported_stance,
                "support_prob": support_prob,
                "phases": phases,
                "stance_weights": stance_weights,
            }
        finally:
            self.train(was_training)

    def get_measurement_operator(
        self,
        arg_emb: Tensor,
        K_max: int,
        target_stance: int | None = None,
        stance_embs: Tensor | None = None,
        stance_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Simplified interface for getting measurement operator (compatible with harness).

        Creates default stance embeddings if not provided, calls forward, returns M.

        Args:
            arg_emb: Argument embedding of shape (embed_dim,).
            K_max: Number of stances (should match self.K_max).
            target_stance: Target stance index (used to create stance_mask if provided).
            stance_embs: Optional stance embeddings of shape (K, embed_dim).
            stance_mask: Optional stance mask of shape (K,).

        Returns:
            Measurement operator M of shape (K, K).
        """
        if stance_embs is None:
            # Create simple default stance embeddings using a local Generator
            # so global RNG state is not affected. Seed is derived from arg_emb
            # for reproducibility without touching global RNG.
            seed = int(arg_emb.abs().sum().item() * 1e6) % (2**32)
            generator = torch.Generator(device=arg_emb.device)
            generator.manual_seed(seed)
            with torch.no_grad():
                stance_embs = torch.randn(
                    K_max, self.embed_dim,
                    dtype=arg_emb.dtype, device=arg_emb.device,
                    generator=generator,
                )

        if stance_mask is None and target_stance is not None:
            # Create mask that highlights the target stance
            stance_mask = torch.zeros(K_max, dtype=torch.bool, device=arg_emb.device)
            stance_mask[target_stance] = True

        # Call forward
        M, _ = self.forward(arg_emb, stance_embs, stance_mask)
        return M

    def extra_repr(self) -> str:
        return f"embed_dim={self.embed_dim}, K_max={self.K_max}, mode={self.mode}"


# ---------------------------------------------------------------------------
# Helper: embed_texts using sentence-transformers with disk caching
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _get_sentence_transformer(model_name: str, device: str | None) -> "SentenceTransformer":
    """Cached loader for SentenceTransformer models."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device=device)
    model.eval()
    return model


def embed_texts(
    texts: list[str],
    model_name: str = "all-MiniLM-L6-v2",
    cache_dir: str | Path | None = None,
    device: torch.device | str | None = None,
    batch_size: int = 32,
    show_progress: bool = False,
) -> Tensor:
    """
    Encode a list of texts into embeddings using sentence-transformers.

    Uses disk caching (based on hash of texts + model_name) to avoid recomputation.
    The model is frozen (no gradients). Model instances are cached in memory via lru_cache.

    Args:
        texts: List of strings to embed.
        model_name: Name of sentence-transformers model (default "all-MiniLM-L6-v2",
            outputs 384-dim embeddings).
        cache_dir: Directory for cache files. Defaults to ~/.cache/reflective_reasoner/embeddings.
        device: Torch device for encoding. Defaults to cuda if available else cpu.
        batch_size: Batch size for encoding.
        show_progress: Whether to show progress bar.

    Returns:
        Tensor of shape (N, embed_dim), dtype=torch.float32, no gradients.
    """
    # Default cache directory
    if cache_dir is None:
        cache_dir = Path.home() / ".cache" / "reflective_reasoner" / "embeddings"
    else:
        cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load model (frozen) - cached via lru_cache
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    # Generate cache key from texts and model (using json.dumps to avoid collision)
    text_hash = hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()[:16]
    cache_key = f"{model_name.replace('/', '_')}_{text_hash}.pt"
    cache_path = cache_dir / cache_key

    # Try loading from cache
    if cache_path.exists():
        try:
            # Load cache on CPU first (for portability), then move to requested device
            cached: Tensor = torch.load(cache_path, map_location="cpu", weights_only=True)
            if cached.shape[0] == len(texts):  # Check batch size matches
                return cached.to(device)
        except Exception:
            pass  # Fall through to recompute

    model = _get_sentence_transformer(model_name, str(device) if device else None)

    # Encode
    with torch.no_grad():
        embeddings = model.encode(  # type: ignore[call-overload]
            texts,  # type: ignore[arg-type]
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_tensor=True,
            device=device,
            normalize_embeddings=True,  # Unit norm embeddings
        )  # type: ignore[no-any-return]

    # Ensure float32 (keep on requested device for parity, move to CPU only for caching)
    embeddings = embeddings.detach().to(torch.float32)

    # Save to cache (always on CPU for portability)
    try:
        torch.save(embeddings.cpu(), cache_path)
    except Exception:
        pass  # Cache write failure is non-fatal

    return embeddings  # type: ignore[no-any-return]
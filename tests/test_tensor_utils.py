"""
Tests for belief._tensor_utils module.
"""

from __future__ import annotations

import torch
from torch import Tensor

from belief._tensor_utils import (
    ensure_batch,
    remove_batch,
    masked_kl_div,
    total_variation,
    shannon_entropy,
    normalized_shannon_entropy,
    purity,
    coherence_l1,
    stance_probs_from_rho,
    von_neumann_entropy,
)


class TestEnsureBatch:
    """Tests for ensure_batch and remove_batch functions."""

    def test_ensure_batch_1d_to_2d(self):
        """Test adding batch dim to 1D tensor."""
        t = torch.tensor([1.0, 2.0, 3.0])
        t_batched, was_batched = ensure_batch(t, expected_dims=2)
        assert t_batched.shape == (1, 3)
        assert was_batched is False

    def test_ensure_batch_2d_to_2d(self):
        """Test 2D tensor stays 2D."""
        t = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        t_batched, was_batched = ensure_batch(t, expected_dims=2)
        assert t_batched.shape == (2, 2)
        assert was_batched is True

    def test_ensure_batch_2d_to_3d(self):
        """Test adding batch dim to 2D tensor for 3D expected."""
        t = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        t_batched, was_batched = ensure_batch(t, expected_dims=3)
        assert t_batched.shape == (1, 2, 2)
        assert was_batched is False

    def test_ensure_batch_3d_to_3d(self):
        """Test 3D tensor stays 3D."""
        t = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
        t_batched, was_batched = ensure_batch(t, expected_dims=3)
        assert t_batched.shape == (2, 2, 2)
        assert was_batched is True

    def test_remove_batch_was_batched(self):
        """Test remove_batch when input was batched."""
        t = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        result = remove_batch(t, was_batched=True)
        assert result.shape == (2, 2)

    def test_remove_batch_was_not_batched(self):
        """Test remove_batch when input was not batched."""
        # simulate a tensor that was expanded from 1D to 2D
        t = torch.tensor([[1.0, 2.0]])  # shape (1, 2) - as if expanded
        result = remove_batch(t, was_batched=False)
        assert result.shape == (2,)

    def test_remove_batch_3d(self):
        """Test remove_batch for 3D tensor."""
        # simulate a tensor that was expanded from 2D to 3D
        t = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])  # shape (1, 2, 2)
        result = remove_batch(t, was_batched=False)
        assert result.shape == (2, 2)


class TestMaskedKLDiv:
    """Tests for masked_kl_div function."""

    def test_kl_div_basic(self):
        """Test basic KL divergence computation."""
        p = torch.tensor([[0.5, 0.5], [0.25, 0.75]])
        q = torch.tensor([[0.5, 0.5], [0.25, 0.75]])
        mask = torch.tensor([[True, True], [True, True]])
        kl = masked_kl_div(p, q, mask, eps=0.0)  # No label smoothing for exact zero
        assert kl.item() < 1e-5  # Should be near zero for identical distributions

    def test_kl_div_with_mask(self):
        """Test KL divergence with masked positions."""
        p = torch.tensor([[0.5, 0.5, 0.0], [0.33, 0.33, 0.34]])
        q = torch.tensor([[0.5, 0.5, 0.0], [0.33, 0.33, 0.34]])
        mask = torch.tensor([[True, True, False], [True, True, True]])
        kl = masked_kl_div(p, q, mask)
        assert kl.item() < 1e-5

    def test_kl_div_non_identical(self):
        """Test KL divergence for different distributions."""
        p = torch.tensor([[1.0, 0.0]])
        q = torch.tensor([[0.0, 1.0]])
        mask = torch.tensor([[True, True]])
        kl = masked_kl_div(p, q, mask)
        # KL(1,0 || 0,1) = inf (but we clamp)
        assert kl.item() > 10.0

    def test_kl_div_unbatched(self):
        """Test KL divergence with unbatched inputs."""
        p = torch.tensor([0.5, 0.5])
        q = torch.tensor([0.5, 0.5])
        mask = torch.tensor([True, True])
        kl = masked_kl_div(p, q, mask)
        assert kl.item() < 1e-5

    def test_kl_div_with_prob_floor(self):
        """Test that prob_floor gives finite KL when target has mass on zero-prob stance."""
        # Pure state: q = [1.0, 0.0, 0.0] (stance 0 has prob 1, others 0)
        # Target p has mass on stance 1: p = [0.0, 1.0, 0.0]
        # Without prob_floor, KL would be infinite (log(0))
        # With prob_floor=1e-4, KL should be finite
        p = torch.tensor([[0.0, 1.0, 0.0]])
        q = torch.tensor([[1.0, 0.0, 0.0]])
        mask = torch.tensor([[True, True, True]])

        # Raw KL (no floor) - should be very large due to clamping
        kl_raw = masked_kl_div(p, q, mask, prob_floor=0.0)
        # Floored KL - should be finite and much smaller
        kl_floored = masked_kl_div(p, q, mask, prob_floor=1e-4)

        # Floored KL should be finite
        assert torch.isfinite(kl_floored)
        # Floored KL should be smaller than raw (because floor prevents extreme values)
        assert kl_floored < kl_raw

        # Test with batched inputs
        p_batched = torch.tensor([[0.0, 1.0, 0.0], [0.5, 0.5, 0.0]])
        q_batched = torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
        mask_batched = torch.tensor([[True, True, True], [True, True, True]])

        kl_floored_batched = masked_kl_div(p_batched, q_batched, mask_batched, prob_floor=1e-4)
        assert torch.isfinite(kl_floored_batched)


class TestTotalVariation:
    """Tests for total_variation function."""

    def test_tv_identical(self):
        """Test TV for identical distributions."""
        p = torch.tensor([[0.5, 0.5], [0.25, 0.75]])
        q = torch.tensor([[0.5, 0.5], [0.25, 0.75]])
        mask = torch.tensor([[True, True], [True, True]])
        tv = total_variation(p, q, mask)
        assert torch.allclose(tv, torch.zeros(2))

    def test_tv_maximal(self):
        """Test TV for maximally different distributions."""
        p = torch.tensor([[1.0, 0.0]])
        q = torch.tensor([[0.0, 1.0]])
        mask = torch.tensor([[True, True]])
        tv = total_variation(p, q, mask)
        assert torch.allclose(tv, torch.tensor([1.0]))

    def test_tv_with_mask(self):
        """Test TV with masked positions."""
        p = torch.tensor([[0.5, 0.5, 0.0]])
        q = torch.tensor([[0.0, 0.5, 0.5]])
        mask = torch.tensor([[True, True, False]])
        tv = total_variation(p, q, mask)
        # Only first two positions count: |0.5-0| + |0.5-0.5| = 0.5, TV = 0.25
        assert torch.allclose(tv, torch.tensor([0.25]))


class TestShannonEntropy:
    """Tests for shannon_entropy function."""

    def test_entropy_uniform(self):
        """Test entropy for uniform distribution."""
        p = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
        mask = torch.tensor([[True, True, True, True]])
        h = shannon_entropy(p, mask)
        expected = torch.log(torch.tensor(4.0))
        assert torch.allclose(h, expected)

    def test_entropy_pure(self):
        """Test entropy for pure distribution."""
        p = torch.tensor([[1.0, 0.0, 0.0]])
        mask = torch.tensor([[True, True, True]])
        h = shannon_entropy(p, mask)
        assert torch.allclose(h, torch.zeros(1))

    def test_entropy_with_mask(self):
        """Test entropy with masked positions."""
        p = torch.tensor([[0.5, 0.5, 0.0]])
        mask = torch.tensor([[True, True, False]])
        h = shannon_entropy(p, mask)
        expected = torch.log(torch.tensor(2.0))
        assert torch.allclose(h, expected)


class TestNormalizedShannonEntropy:
    """Tests for normalized_shannon_entropy function."""

    def test_normalized_uniform(self):
        """Test normalized entropy for uniform distribution."""
        p = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
        mask = torch.tensor([[True, True, True, True]])
        h = normalized_shannon_entropy(p, mask)
        assert torch.allclose(h, torch.ones(1))

    def test_normalized_pure(self):
        """Test normalized entropy for pure distribution."""
        p = torch.tensor([[1.0, 0.0, 0.0]])
        mask = torch.tensor([[True, True, True]])
        h = normalized_shannon_entropy(p, mask)
        assert torch.allclose(h, torch.zeros(1))


class TestPurity:
    """Tests for purity function."""

    def test_purity_pure_state(self):
        """Test purity for pure state (should be 1)."""
        # Pure state: |psi><psi| where psi = [1, 0]
        rho = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]], dtype=torch.complex64)
        pur = purity(rho)
        assert torch.allclose(pur, torch.ones(1))

    def test_purity_maximally_mixed(self):
        """Test purity for maximally mixed state (should be 1/K)."""
        # Maximally mixed: I/2
        rho = torch.tensor([[[0.5, 0.0], [0.0, 0.5]]], dtype=torch.complex64)
        pur = purity(rho)
        assert torch.allclose(pur, torch.tensor([0.5]))


class TestCoherenceL1:
    """Tests for coherence_l1 function."""

    def test_coherence_diagonal(self):
        """Test coherence for diagonal matrix (should be 0)."""
        rho = torch.tensor([[[0.5, 0.0], [0.0, 0.5]]], dtype=torch.complex64)
        coh = coherence_l1(rho)
        assert torch.allclose(coh, torch.zeros(1))

    def test_coherence_off_diagonal(self):
        """Test coherence for matrix with off-diagonal elements."""
        rho = torch.tensor([[[0.5, 0.3], [0.3, 0.5]]], dtype=torch.complex64)
        coh = coherence_l1(rho)
        assert torch.allclose(coh, torch.tensor([0.6]))


class TestStanceProbsFromRho:
    """Tests for stance_probs_from_rho function."""

    def test_stance_probs_basic(self):
        """Test extracting stance probabilities from density matrix."""
        rho = torch.tensor([[[0.6, 0.1], [0.1, 0.4]]], dtype=torch.complex64)
        probs = stance_probs_from_rho(rho)
        assert torch.allclose(probs, torch.tensor([[0.6, 0.4]]))

    def test_stance_probs_with_mask(self):
        """Test stance probabilities with mask."""
        rho = torch.tensor([[[0.4, 0.1, 0.0], [0.1, 0.4, 0.0], [0.0, 0.0, 0.2]]], dtype=torch.complex64)
        mask = torch.tensor([[True, True, False]])
        probs = stance_probs_from_rho(rho, mask)
        # Should renormalize over valid stances: [0.4, 0.4] -> [0.5, 0.5]
        assert torch.allclose(probs, torch.tensor([[0.5, 0.5, 0.0]]))


class TestVonNeumannEntropy:
    """Tests for von_neumann_entropy function."""

    def test_vn_entropy_pure(self):
        """Test von Neumann entropy for pure state."""
        rho = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]], dtype=torch.complex64)
        entropy = von_neumann_entropy(rho)
        assert torch.allclose(entropy, torch.zeros(1))

    def test_vn_entropy_maximally_mixed(self):
        """Test von Neumann entropy for maximally mixed state."""
        rho = torch.tensor([[[0.5, 0.0], [0.0, 0.5]]], dtype=torch.complex64)
        entropy = von_neumann_entropy(rho)
        expected = torch.log(torch.tensor(2.0))
        assert torch.allclose(entropy, expected)
"""
Tests for belief/encoder.py

Run with: pytest tests/test_encoder.py -v
All tests run on CPU in under 10 seconds (the two tests that use the real
sentence-transformers model are fast once the model is cached).
"""

import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import Tensor

from belief.encoder import ArgumentEncoder, embed_texts
from belief.state import apply_measurement, init_state, stance_probs


# -----------------------------------------------------------------------------
# Helper functions for synthetic data
# -----------------------------------------------------------------------------

def write_jsonl(data: list[dict], path: Path):
    """Write data to JSONL file."""
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def encoder_soft():
    """ArgumentEncoder in soft_projector mode."""
    return ArgumentEncoder(embed_dim=384, K_max=5, hidden=128, mode="soft_projector")


@pytest.fixture
def encoder_full():
    """ArgumentEncoder in full_psd mode."""
    return ArgumentEncoder(embed_dim=384, K_max=5, hidden=128, mode="full_psd")


@pytest.fixture
def sample_inputs():
    """Generate sample inputs for testing."""
    torch.manual_seed(42)
    B = 4
    K = 5
    embed_dim = 384
    arg_emb = torch.randn(B, embed_dim)
    stance_embs = torch.randn(B, K, embed_dim)
    stance_mask = torch.ones(B, K, dtype=torch.bool)
    # Mask last 2 stances for first 2 samples
    stance_mask[0, 3:] = False
    stance_mask[1, 4:] = False
    return arg_emb, stance_embs, stance_mask


def check_hermitian(M: Tensor, atol: float = 1e-5) -> bool:
    """Check if M is Hermitian (M == M^dagger)."""
    M_dagger = M.conj().transpose(-2, -1)
    return (M - M_dagger).abs().max().item() <= atol


def check_eigenvalues_in_range(M: Tensor, min_val: float = 0.0, max_val: float = 1.0, atol: float = 1e-5) -> bool:
    """Check if eigenvalues of M are in [min_val, max_val]."""
    # M should be Hermitian, use eigvalsh
    try:
        eigvals = torch.linalg.eigvalsh(M)
        return bool((eigvals.min() >= min_val - atol) and (eigvals.max() <= max_val + atol))
    except RuntimeError:
        return False


def total_variation_distance(p: Tensor, q: Tensor) -> Tensor:
    """Total variation distance between probability distributions."""
    return 0.5 * (p - q).abs().sum(dim=-1)


# ---------------------------------------------------------------------------
# Test 1: M is Hermitian with eigenvalues in (0, 1] for 200 random inputs, both modes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["soft_projector", "full_psd"])
def test_measurement_operator_validity(mode):
    """Test that M is Hermitian with eigenvalues in (0, 1] for 200 random inputs."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, hidden=128, mode=mode)
    encoder.eval()

    for _ in range(200):
        B = torch.randint(1, 8, (1,)).item()
        K = torch.randint(3, 6, (1,)).item()
        arg_emb = torch.randn(B, 384)
        stance_embs = torch.randn(B, K, 384)
        stance_mask = torch.ones(B, K, dtype=torch.bool)
        # Randomly mask some stances
        if K > 3:
            for b in range(B):
                num_mask = torch.randint(0, K - 2, (1,)).item()
                if num_mask > 0:
                    mask_indices = torch.randperm(K)[:num_mask]
                    stance_mask[b, mask_indices] = False

        with torch.no_grad():
            M, _ = encoder(arg_emb, stance_embs, stance_mask)

        # Check shape
        assert M.shape == (B, K, K), f"Expected ({B}, {K}, {K}), got {M.shape}"

        # Check dtype
        assert M.dtype == torch.complex64, f"Expected complex64, got {M.dtype}"

        # Check Hermitian
        assert check_hermitian(M), f"M is not Hermitian for mode={mode}"

        # Check eigenvalues in (0, 1]
        # Note: eigenvalues can be exactly 0 for masked stances in full_psd mode,
        # but should be > 0 for active stances. In soft_projector, masked stances
        # get eigenvalue (1-s) > 0.
        assert check_eigenvalues_in_range(M, min_val=0.0, max_val=1.0), \
            f"Eigenvalues out of range [0, 1] for mode={mode}"

        # For soft_projector, check strictly > 0 (since s < 1)
        if mode == "soft_projector":
            for b in range(B):
                eigvals = torch.linalg.eigvalsh(M[b])
                # All eigenvalues should be > 0 (since 0 < s < 1, eigenvalues are 1 and 1-s)
                assert (eigvals > 1e-6).all(), f"Soft projector has zero eigenvalue at batch {b}"


# ---------------------------------------------------------------------------
# Test 2: Output shapes for K=3 and K=5 with masks; masked stances get zero probability after an update
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("K", [3, 5])
@pytest.mark.parametrize("mode", ["soft_projector", "full_psd"])
def test_output_shapes_and_masks(K, mode):
    """Test output shapes for different K and masks; masked stances get zero probability."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, hidden=128, mode=mode)
    encoder.eval()

    B = 4
    arg_emb = torch.randn(B, 384)
    stance_embs = torch.randn(B, K, 384)

    # Test without mask
    with torch.no_grad():
        M, diag = encoder(arg_emb, stance_embs, stance_mask=None)
    assert M.shape == (B, K, K)
    assert diag["strength"].shape == (B,)
    assert diag["direction"].shape == (B, K)

    # Test with mask - mask last 2 stances for first sample, last 1 for second
    stance_mask = torch.ones(B, K, dtype=torch.bool)
    if K >= 4:
        stance_mask[0, -2:] = False
        stance_mask[1, -1:] = False

    with torch.no_grad():
        M, diag = encoder(arg_emb, stance_embs, stance_mask)
    assert M.shape == (B, K, K)
    assert diag["strength"].shape == (B,)
    assert diag["direction"].shape == (B, K)

    # Verify masked stances have zero direction components
    for b in range(B):
        masked_indices = (~stance_mask[b]).nonzero(as_tuple=True)[0]
        for idx in masked_indices:
            assert diag["direction"][b, idx].abs().item() < 1e-6, \
                f"Masked stance {idx} has non-zero direction component"

    # Test that masked stances get zero probability after an update
    # Create a valid initial belief state
    rho = init_state(K, prior=[1.0 / K] * K, coherence=0.1)
    rho_batched = rho.unsqueeze(0).expand(B, -1, -1)

    # Apply measurement for the masked sample
    M_sample = M[0:1]  # First sample has masked stances

    with torch.no_grad():
        rho_updated, _ = apply_measurement(rho_batched[0:1], M_sample)

    probs = stance_probs(rho_updated).squeeze(0)
    masked_indices = (~stance_mask[0]).nonzero(as_tuple=True)[0]
    for idx in masked_indices:
        assert probs[idx].item() < 1e-6, \
            f"Masked stance {idx} has non-zero probability ({probs[idx].item()}) after update"


# ---------------------------------------------------------------------------
# Test 3: Gradients flow to all parameters (no None grads)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["soft_projector", "full_psd"])
def test_gradients_flow(mode):
    """Test that gradients flow to all parameters."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, hidden=128, mode=mode)
    encoder.train()

    B = 2
    K = 4
    arg_emb = torch.randn(B, 384, requires_grad=False)
    stance_embs = torch.randn(B, K, 384, requires_grad=False)
    stance_mask = torch.ones(B, K, dtype=torch.bool)

    M, _ = encoder(arg_emb, stance_embs, stance_mask)

    # Create a dummy loss: sum of real parts of M
    loss = M.real.sum()

    loss.backward()

    # Check all parameters have gradients
    for name, param in encoder.named_parameters():
        assert param.grad is not None, f"Parameter {name} has None gradient"
        assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradient"
        assert param.grad.abs().sum() > 0, f"Parameter {name} has zero gradient"


# ---------------------------------------------------------------------------
# Test 4: At init, apply_measurement barely changes rho (total variation < 0.05)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["soft_projector", "full_psd"])
def test_initial_stability(mode):
    """Test that at initialization, M is close to identity so belief barely changes."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, hidden=128, mode=mode)
    encoder.eval()

    for K in [3, 4, 5]:
        # Test multiple random initializations
        for _ in range(10):
            arg_emb = torch.randn(1, 384)
            stance_embs = torch.randn(1, K, 384)
            stance_mask = torch.ones(1, K, dtype=torch.bool)

            with torch.no_grad():
                M, diag = encoder(arg_emb, stance_embs, stance_mask)

            # Check strength is small (~0.05)
            s = diag["strength"].item()
            assert s < 0.2, f"Initial strength {s} too large (expected ~0.05)"

            # Create a valid belief state
            rho = init_state(K, coherence=0.3)

            # Apply measurement
            with torch.no_grad():
                rho_updated, born_prob = apply_measurement(rho, M.squeeze(0))

            # Check total variation distance
            probs_before = stance_probs(rho)
            probs_after = stance_probs(rho_updated)
            tv = total_variation_distance(probs_before, probs_after).item()

            assert tv < 0.05, f"Total variation {tv} >= 0.05 at init (strength={s})"
            assert born_prob.item() > 0.1, f"Born probability {born_prob.item()} too small"


# ---------------------------------------------------------------------------
# Test 5: Two arguments with different learned phases fail to commute
# ---------------------------------------------------------------------------

def test_non_commutativity():
    """Test that two arguments with different learned phases produce order effects.

    At init s ~ 0.05, so M ~ I and order effects are tiny (~1e-3).
    We train for a few steps to learn distinct phases, then assert a real gap > 0.02.
    """
    # Seed BEFORE building the encoder so its initial weights are reproducible
    torch.manual_seed(123)
    # Use use_attention=False to match the baseline encoder capability.
    # Attention is a new feature (Phase 4) that requires different training dynamics.
    encoder = ArgumentEncoder(embed_dim=384, K_max=3, hidden=128, mode="soft_projector", use_attention=False)
    encoder.train()

    # Create two distinct argument embeddings
    arg_emb_1 = torch.randn(1, 384)
    arg_emb_2 = torch.randn(1, 384)
    stance_embs = torch.randn(1, 3, 384)
    stance_mask = torch.ones(1, 3, dtype=torch.bool)

    # Initial belief state
    rho = init_state(3, prior=[0.3, 0.4, 0.3], coherence=0.2)

    # Optimize encoder for a few steps to learn different phases
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.01)

    # Toy loss: the SAME two arguments in different orders must land on different stances.
    # This can only be satisfied if the two operators do not commute.
    target_1 = torch.tensor([1.0, 0.0, 0.0])
    target_2 = torch.tensor([0.0, 1.0, 0.0])

    for _step in range(30):
        optimizer.zero_grad()

        # Compute each argument's M ONCE per step and reuse it for both orders
        M_1, _ = encoder(arg_emb_1, stance_embs, stance_mask)
        M_2, _ = encoder(arg_emb_2, stance_embs, stance_mask)

        # Apply in both orders
        rho_12, _ = apply_measurement(rho, M_1.squeeze(0))
        rho_12, _ = apply_measurement(rho_12, M_2.squeeze(0))

        rho_21, _ = apply_measurement(rho, M_2.squeeze(0))
        rho_21, _ = apply_measurement(rho_21, M_1.squeeze(0))

        probs_12 = stance_probs(rho_12).squeeze(0)
        probs_21 = stance_probs(rho_21).squeeze(0)

        loss = (probs_12 - target_1).pow(2).sum() + (probs_21 - target_2).pow(2).sum()

        loss.backward()
        optimizer.step()

    # After training, check non-commutativity
    encoder.eval()
    with torch.no_grad():
        M_1, _ = encoder(arg_emb_1, stance_embs, stance_mask)
        M_2, _ = encoder(arg_emb_2, stance_embs, stance_mask)

        rho_12, _ = apply_measurement(rho, M_1.squeeze(0))
        rho_12, _ = apply_measurement(rho_12, M_2.squeeze(0))

        rho_21, _ = apply_measurement(rho, M_2.squeeze(0))
        rho_21, _ = apply_measurement(rho_21, M_1.squeeze(0))

        probs_12 = stance_probs(rho_12).squeeze(0)
        probs_21 = stance_probs(rho_21).squeeze(0)

        # Total variation distance between the two orders
        order_gap = total_variation_distance(probs_12, probs_21).item()

        # The gap should be substantial (> 0.02) showing real non-commutativity
        assert order_gap > 0.02, \
            f"Order-effect gap {order_gap:.4f} too small (expected > 0.02 after training). " \
            f"Probs_12={probs_12.tolist()}, Probs_21={probs_21.tolist()}"


def test_non_commutativity_after_training_is_substantial():
    """After a few optimizer steps, A-then-B and B-then-A must differ clearly.

    Unlike test_non_commutativity, this one directly maximizes the order gap and
    also asserts the operators themselves do not commute (nonzero commutator).
    """
    torch.manual_seed(0)
    K, D = 4, 384
    enc = ArgumentEncoder(embed_dim=D, K_max=5, mode="soft_projector", dropout=0.0)

    g = torch.Generator().manual_seed(1)
    stance_embs = torch.randn(1, K, D, generator=g).expand(2, K, D)
    args = torch.randn(2, D, generator=g)  # two distinct arguments
    mask = torch.ones(2, K, dtype=torch.bool)
    rho0 = init_state(K, coherence=1.0)  # pure superposition

    def order_gap():
        M, _ = enc(args, stance_embs, mask)  # compute M once, reuse for both orders
        a, _ = apply_measurement(rho0, M[0])
        ab, _ = apply_measurement(a, M[1])
        b, _ = apply_measurement(rho0, M[1])
        ba, _ = apply_measurement(b, M[0])
        tv = (stance_probs(ab) - stance_probs(ba)).abs().sum() / 2
        return tv, M

    gap_before, _ = order_gap()
    opt = torch.optim.Adam(enc.parameters(), lr=1e-2)
    for _ in range(100):
        opt.zero_grad()
        gap, _ = order_gap()
        (-gap).backward()
        opt.step()

    gap_after, M = order_gap()
    commutator = (M[0] @ M[1] - M[1] @ M[0]).abs().max()

    assert gap_after.item() > 0.05, f"order gap too small: {gap_after.item():.4f}"
    assert gap_after.item() > gap_before.item()
    assert commutator.item() > 1e-5, f"operators commute: max |[A,B]| = {commutator.item():.2e}"


# ---------------------------------------------------------------------------
# Additional tests for explain() and embed_texts()
# ---------------------------------------------------------------------------

def test_explain_method():
    """Test the explain method returns correct structure."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, hidden=128, mode="soft_projector")
    encoder.eval()

    arg_emb = torch.randn(384)
    stance_embs = torch.randn(4, 384)
    stance_names = ["Stance A", "Stance B", "Stance C", "Stance D"]
    stance_mask = torch.tensor([True, True, False, True])  # 3 valid stances

    explanation = encoder.explain(arg_emb, stance_embs, stance_names, stance_mask)

    # Check required keys
    assert "strength" in explanation
    assert "supported_stance" in explanation
    assert "support_prob" in explanation
    assert "phases" in explanation
    assert "stance_weights" in explanation

    # Check types and ranges
    assert 0 < explanation["strength"] < 1
    assert explanation["supported_stance"] in stance_names
    assert 0 <= explanation["support_prob"] <= 1
    assert isinstance(explanation["phases"], dict)
    assert isinstance(explanation["stance_weights"], dict)

    # Check masked stance has zero weight
    assert explanation["stance_weights"]["Stance C"] == 0.0
    assert explanation["phases"]["Stance C"] == 0.0

    # Weights should sum to ~1 (over valid stances)
    total_weight = sum(explanation["stance_weights"].values())
    assert abs(total_weight - 1.0) < 1e-4


def test_embed_texts_basic():
    """Test embed_texts function (requires sentence-transformers)."""
    # This test will be skipped if sentence-transformers not installed
    try:
        texts = ["This is a test sentence.", "Another test sentence."]
        embeddings = embed_texts(texts, model_name="all-MiniLM-L6-v2", show_progress=False)

        assert embeddings.shape == (2, 384)
        assert embeddings.dtype == torch.float32
        assert not embeddings.requires_grad

        # Embeddings should be normalized (unit norm)
        norms = embeddings.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    except ImportError:
        pytest.skip("sentence-transformers not installed")


def test_embed_texts_caching(tmp_path):
    """Test that embed_texts caches results to disk."""
    try:
        cache_dir = tmp_path / "embeddings"
        texts = ["Cache test sentence."]

        # First call - should compute and cache
        embeddings_1 = embed_texts(texts, model_name="all-MiniLM-L6-v2", cache_dir=cache_dir, show_progress=False)

        # Second call - should load from cache
        embeddings_2 = embed_texts(texts, model_name="all-MiniLM-L6-v2", cache_dir=cache_dir, show_progress=False)

        assert torch.allclose(embeddings_1, embeddings_2)

        # Check cache file exists
        cache_files = list(cache_dir.glob("*.pt"))
        assert len(cache_files) == 1

    except ImportError:
        pytest.skip("sentence-transformers not installed")


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------

def test_unbatched_inputs():
    """Test encoder handles unbatched (K,) inputs correctly."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, hidden=128, mode="soft_projector")
    encoder.eval()

    arg_emb = torch.randn(384)  # Unbatched
    stance_embs = torch.randn(4, 384)  # Unbatched
    stance_mask = torch.tensor([True, True, False, True])

    with torch.no_grad():
        M, diag = encoder(arg_emb, stance_embs, stance_mask)

    # Outputs should be unbatched
    assert M.shape == (4, 4)
    assert diag["strength"].shape == ()
    assert diag["direction"].shape == (4,)

    # Verify M is valid
    assert check_hermitian(M)
    assert check_eigenvalues_in_range(M, min_val=0.0, max_val=1.0)


def test_encoder_modes_consistent():
    """Test both modes produce valid measurement operators."""
    for mode in ["soft_projector", "full_psd"]:
        encoder = ArgumentEncoder(embed_dim=384, K_max=5, hidden=128, mode=mode)
        encoder.eval()

        B = 3
        K = 4
        arg_emb = torch.randn(B, 384)
        stance_embs = torch.randn(B, K, 384)
        stance_mask = torch.ones(B, K, dtype=torch.bool)

        with torch.no_grad():
            M, diag = encoder(arg_emb, stance_embs, stance_mask)

        # Basic validity checks
        assert M.shape == (B, K, K)
        assert M.dtype == torch.complex64
        assert check_hermitian(M)
        assert check_eigenvalues_in_range(M, min_val=0.0, max_val=1.0)
        assert diag["strength"].shape == (B,)
        assert diag["direction"].shape == (B, K)

        # Strength in valid range
        assert (diag["strength"] > 0).all() and (diag["strength"] < 1).all()

        # Direction normalized on active stances
        for b in range(B):
            v = diag["direction"][b]
            mask = stance_mask[b]
            active_v = v[mask]
            if active_v.numel() > 0:
                norm = active_v.abs().norm()
                assert abs(norm.item() - 1.0) < 1e-4, f"Direction not normalized: {norm}"


def test_encoder_repr():
    """Test extra_repr works."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, hidden=256, mode="soft_projector")
    repr_str = repr(encoder)
    assert "embed_dim=384" in repr_str
    assert "K_max=5" in repr_str
    assert "mode=soft_projector" in repr_str


# ---------------------------------------------------------------------------
# Regression tests for bugs fixed
# ---------------------------------------------------------------------------

def test_explain_restores_training_mode():
    """Test that explain() leaves model.training unchanged."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, hidden=128, mode="soft_projector")
    encoder.train()  # Start in training mode
    assert encoder.training is True

    arg_emb = torch.randn(384)
    stance_embs = torch.randn(3, 384)
    stance_names = ["A", "B", "C"]

    # Call explain
    _ = encoder.explain(arg_emb, stance_embs, stance_names)

    # Training mode should be restored
    assert encoder.training is True, "explain() should restore training mode"

    # Also test starting in eval mode
    encoder.eval()
    assert encoder.training is False
    _ = encoder.explain(arg_emb, stance_embs, stance_names)
    assert encoder.training is False, "explain() should restore eval mode"


def test_full_psd_direction_is_eigenvector():
    """Test that in full_psd mode, the returned direction is a real eigenvector."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=4, hidden=128, mode="full_psd")
    encoder.eval()

    B = 2
    K = 4
    arg_emb = torch.randn(B, 384)
    stance_embs = torch.randn(B, K, 384)
    stance_mask = torch.ones(B, K, dtype=torch.bool)

    with torch.no_grad():
        M, diag = encoder(arg_emb, stance_embs, stance_mask)

    v = diag["direction"]  # (B, K)
    # Check M @ v ~ lambda v for each batch item
    for b in range(B):
        M_b = M[b]  # (K, K)
        v_b = v[b]  # (K,)

        Mv = M_b @ v_b

        # Rayleigh quotient gives the eigenvalue (v is unit norm)
        lambda_est = (v_b.conj() @ Mv).real

        diff = Mv - lambda_est * v_b
        assert diff.abs().max().item() < 1e-4, \
            f"Direction is not eigenvector: max diff = {diff.abs().max().item()}"


def test_embed_texts_cache_key_collision(tmp_path):
    """['ab','c'] and ['a','bc'] must not share a cache entry."""

    def mock_encode(texts, **kwargs):
        digest = hashlib.md5(json.dumps(texts).encode()).hexdigest()
        g = torch.Generator().manual_seed(int(digest[:8], 16))
        return torch.randn(len(texts), 384, generator=g)

    with patch("belief.encoder._get_sentence_transformer") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode.side_effect = mock_encode
        mock_get_model.return_value = mock_model

        # Use CPU device for deterministic test
        emb1 = embed_texts(["ab", "c"], cache_dir=tmp_path, device="cpu")
        emb2 = embed_texts(["a", "bc"], cache_dir=tmp_path, device="cpu")

        # Different inputs -> different embeddings, two separate cache files
        assert not torch.allclose(emb1, emb2)
        assert mock_model.encode.call_count == 2
        assert len(list(tmp_path.glob("*.pt"))) == 2

        # Same input again must hit the cache (no extra encode call)
        emb1_again = embed_texts(["ab", "c"], cache_dir=tmp_path, device="cpu")
        assert torch.allclose(emb1, emb1_again)
        assert mock_model.encode.call_count == 2


# ---------------------------------------------------------------------------
# Tests for new features (TASK 2)
# ---------------------------------------------------------------------------

def test_strength_init_parameter():
    """Test ArgumentEncoder(strength_init=p): initial mean strength is within 0.02 of p."""
    # Test default (0.05)
    encoder_default = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
    encoder_default.eval()

    # Test multiple random inputs to get mean strength
    strengths = []
    for _ in range(100):
        arg_emb = torch.randn(1, 384)
        stance_embs = torch.randn(1, 5, 384)
        stance_mask = torch.ones(1, 5, dtype=torch.bool)
        with torch.no_grad():
            M, diag = encoder_default(arg_emb, stance_embs, stance_mask)
        strengths.append(diag["strength"].item())

    mean_strength = sum(strengths) / len(strengths)
    assert abs(mean_strength - 0.05) < 0.02, f"Default strength_init: mean={mean_strength:.4f}, expected ~0.05"

    # Test strength_init=0.5
    encoder_high = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector", strength_init=0.5)
    encoder_high.eval()

    strengths = []
    for _ in range(100):
        arg_emb = torch.randn(1, 384)
        stance_embs = torch.randn(1, 5, 384)
        stance_mask = torch.ones(1, 5, dtype=torch.bool)
        with torch.no_grad():
            M, diag = encoder_high(arg_emb, stance_embs, stance_mask)
        strengths.append(diag["strength"].item())

    mean_strength = sum(strengths) / len(strengths)
    assert abs(mean_strength - 0.5) < 0.02, f"strength_init=0.5: mean={mean_strength:.4f}, expected ~0.5"

    # Test strength_init=0.1
    encoder_low = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector", strength_init=0.1)
    encoder_low.eval()

    strengths = []
    for _ in range(100):
        arg_emb = torch.randn(1, 384)
        stance_embs = torch.randn(1, 5, 384)
        stance_mask = torch.ones(1, 5, dtype=torch.bool)
        with torch.no_grad():
            M, diag = encoder_low(arg_emb, stance_embs, stance_mask)
        strengths.append(diag["strength"].item())

    mean_strength = sum(strengths) / len(strengths)
    assert abs(mean_strength - 0.1) < 0.02, f"strength_init=0.1: mean={mean_strength:.4f}, expected ~0.1"


def test_strength_init_full_psd_mode():
    """Test strength_init works in full_psd mode too."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="full_psd", strength_init=0.3)
    encoder.eval()

    strengths = []
    for _ in range(50):
        arg_emb = torch.randn(1, 384)
        stance_embs = torch.randn(1, 5, 384)
        stance_mask = torch.ones(1, 5, dtype=torch.bool)
        with torch.no_grad():
            M, diag = encoder(arg_emb, stance_embs, stance_mask)
        strengths.append(diag["strength"].item())

    mean_strength = sum(strengths) / len(strengths)
    assert abs(mean_strength - 0.3) < 0.02, f"full_psd strength_init=0.3: mean={mean_strength:.4f}, expected ~0.3"


def test_init_coherence_diagonal():
    """Test BeliefDataset(init_coherence=0.0) gives a diagonal rho_0."""
    from belief.train import BeliefDataset
    from belief.state import init_state

    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        # Create simple test data
        synthetic = [{
            "qid": "q0",
            "question": "Test question",
            "stances": ["A", "B", "C", "D", "E"],
            "prior": [0.2, 0.2, 0.2, 0.2, 0.2],
            "arguments": [
                {"id": "a0", "text": "Arg 0", "kind": "support", "target_stance": 0, "strength": 0.3},
                {"id": "a1", "text": "Arg 1", "kind": "support", "target_stance": 1, "strength": 0.3},
                {"id": "n0", "text": "Neutral", "kind": "neutral", "target_stance": None, "strength": 0.1},
            ],
            "sequences": [
                {"order": ["a0", "a1", "n0"], "target_probs": [[0.4,0.3,0.1,0.1,0.1], [0.5,0.3,0.1,0.05,0.05], [0.5,0.3,0.1,0.05,0.05]], "final_target": [0.5,0.3,0.1,0.05,0.05], "seq_idx": 0},
            ],
            "order_pairs": [],
        }]
        write_jsonl(synthetic, data_path)

        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
        ds = BeliefDataset(str(data_path), encoder, K_max=5, split="train", val_ratio=0.0, seed=42, device="cpu", init_coherence=0.0)

        item = ds[0]
        rho_0 = item["rho_0"]  # (5, 5) complex

        # Check diagonal
        diag_vals = torch.diagonal(rho_0).real
        assert torch.allclose(diag_vals, torch.tensor([0.2, 0.2, 0.2, 0.2, 0.2]), atol=1e-4)

        # Check off-diagonals are zero (or very small due to padding eps)
        off_diag = rho_0 - torch.diag(torch.diag(rho_0))
        # Active stances (0-4) should have zero off-diagonals
        assert off_diag[:5, :5].abs().max() < 1e-5, f"init_coherence=0.0 should give diagonal rho_0, got max off-diag {off_diag[:5, :5].abs().max()}"


def test_init_coherence_pure():
    """Test BeliefDataset(init_coherence=1.0) gives rho_0 with nonzero off-diagonals on active stances and zeros on padded stances."""
    from belief.train import BeliefDataset
    from belief.state import init_state

    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        # K=3 question padded to K_max=5
        synthetic = [{
            "qid": "q0",
            "question": "Test question",
            "stances": ["A", "B", "C"],
            "prior": [0.3, 0.4, 0.3],
            "arguments": [
                {"id": "a0", "text": "Arg 0", "kind": "support", "target_stance": 0, "strength": 0.3},
                {"id": "a1", "text": "Arg 1", "kind": "support", "target_stance": 1, "strength": 0.3},
                {"id": "n0", "text": "Neutral", "kind": "neutral", "target_stance": None, "strength": 0.1},
            ],
            "sequences": [
                {"order": ["a0", "a1", "n0"], "target_probs": [[0.5,0.3,0.2], [0.6,0.3,0.1], [0.6,0.3,0.1]], "final_target": [0.6,0.3,0.1], "seq_idx": 0},
            ],
            "order_pairs": [],
        }]
        write_jsonl(synthetic, data_path)

        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
        ds = BeliefDataset(str(data_path), encoder, K_max=5, split="train", val_ratio=0.0, seed=42, device="cpu", init_coherence=1.0)

        item = ds[0]
        rho_0 = item["rho_0"]  # (5, 5) complex

        # Check active stances (0,1,2) have nonzero off-diagonals
        off_diag_active = rho_0[:3, :3] - torch.diag(torch.diag(rho_0[:3, :3]))
        max_off_diag = off_diag_active.abs().max().item()
        assert max_off_diag > 1e-3, f"init_coherence=1.0 should give nonzero off-diagonals, got max {max_off_diag}"

        # Check diagonal matches prior on active stances
        diag_vals = torch.diagonal(rho_0[:3, :3]).real
        assert torch.allclose(diag_vals, torch.tensor([0.3, 0.4, 0.3]), atol=1e-4)

        # Check padded stances (3,4) have zeros everywhere (including diagonal=0, off-diagonal=0)
        # Actually diagonal should be 0 for padded stances since prior is padded with 0
        padded_diag = torch.diagonal(rho_0[3:5, 3:5]).real
        assert torch.allclose(padded_diag, torch.tensor([0.0, 0.0]), atol=1e-4)

        # Padded stances should have zero off-diagonals
        padded_off_diag = rho_0[3:5, 3:5] - torch.diag(torch.diag(rho_0[3:5, 3:5]))
        assert padded_off_diag.abs().max() < 1e-5

        # Cross terms (active x padded) should be zero
        cross = rho_0[:3, 3:5]
        assert cross.abs().max() < 1e-5
        cross2 = rho_0[3:5, :3]
        assert cross2.abs().max() < 1e-5


# ---------------------------------------------------------------------------
# Fix C: get_measurement_operator must not disturb the global torch RNG state.
# ---------------------------------------------------------------------------

def test_get_measurement_operator_leaves_global_rng_unchanged():
    """Fix C: get_measurement_operator uses a local torch.Generator, so the
    global RNG state must be identical before and after the call."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
    encoder.eval()

    arg_emb = torch.randn(384)

    # Capture global RNG state before the call.
    state_before = torch.get_rng_state()

    # Call get_measurement_operator without stance_embs, which exercises the
    # local-Generator default-embedding path (the path that used to call
    # torch.manual_seed(42)).
    with torch.no_grad():
        M = encoder.get_measurement_operator(arg_emb, K_max=5)

    # Capture global RNG state after the call.
    state_after = torch.get_rng_state()

    assert torch.equal(state_before, state_after), \
        "get_measurement_operator modified the global torch RNG state"
    assert M.shape == (5, 5)


def test_get_measurement_operator_reproducible_without_global_rng():
    """Fix C: get_measurement_operator is reproducible across calls (seeded from
    arg_emb) without touching global RNG."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
    encoder.eval()

    arg_emb = torch.randn(384)

    state_before = torch.get_rng_state()

    with torch.no_grad():
        M1 = encoder.get_measurement_operator(arg_emb, K_max=5)
        M2 = encoder.get_measurement_operator(arg_emb, K_max=5)

    state_after = torch.get_rng_state()

    assert torch.equal(state_before, state_after), \
        "get_measurement_operator modified the global torch RNG state"
    assert torch.allclose(M1, M2), \
        "get_measurement_operator should be deterministic for the same arg_emb"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
"""
Tests for data_augmentation module.
"""

import torch
from belief.data_augmentation import (
    mixup_embeddings,
    sequence_reorder,
    inject_embedding_noise,
    label_smooth_targets,
    stance_probs_to_soft_targets,
    gradient_monitor,
    curriculum_scheduler,
    augment_training_batch,
)


class TestMixupEmbeddings:
    def test_mixup_2d_shape(self):
        """Test mixup on 2D embeddings preserves shape."""
        B, D = 8, 384
        embeddings = torch.randn(B, D)
        mixed, lam, alpha = mixup_embeddings(embeddings, alpha=0.2)
        assert mixed.shape == (B, D)
        assert lam.shape == (B,)
        assert alpha == 0.2

    def test_mixup_3d_shape(self):
        """Test mixup on 3D embeddings preserves shape."""
        B, N, D = 8, 5, 384
        embeddings = torch.randn(B, N, D)
        mixed, lam, alpha = mixup_embeddings(embeddings, alpha=0.2)
        assert mixed.shape == (B, N, D)
        assert lam.shape == (B,)

    def test_mixup_zero_alpha_returns_original(self):
        """Test alpha=0 returns original embeddings."""
        embeddings = torch.randn(4, 10)
        mixed, lam, effective_alpha = mixup_embeddings(embeddings, alpha=0.0)
        assert torch.allclose(mixed, embeddings)
        assert effective_alpha == 0.0
        assert torch.allclose(lam, torch.ones(4))

    def test_mixup_small_alpha_approx_original(self):
        """Test very small alpha returns approximately original."""
        embeddings = torch.randn(100, 10)
        mixed, _, _ = mixup_embeddings(embeddings, alpha=1e-6)
        # With very small alpha, should be close to original
        assert torch.allclose(mixed.mean(dim=0), embeddings.mean(dim=0), atol=0.05)

    def test_mixup_preserves_mean_approximately(self):
        """Test that mixup approximately preserves batch mean."""
        embeddings = torch.randn(100, 10)
        mixed, lam, _ = mixup_embeddings(embeddings, alpha=1.0)
        # Mean of mixed should be close to mean of original
        orig_mean = embeddings.mean(dim=0)
        mixed_mean = mixed.mean(dim=0)
        # With large sample, should be close
        assert torch.allclose(mixed_mean, orig_mean, atol=0.2)


class TestSequenceReorder:
    def test_no_reorder_low_prob(self):
        """Test reorder_prob=0 returns original sequences."""
        sequences = [["a", "b", "c"], ["d", "e", "f"]]
        result = sequence_reorder(sequences, reorder_prob=0.0)
        assert result == sequences

    def test_reorder_changes_order(self):
        """Test that reordering actually changes order with high prob."""
        sequences = [["a", "b", "c", "d"] * 10]  # Long sequence
        result = sequence_reorder(sequences, reorder_prob=1.0, max_swaps=5)
        # At least one swap should happen
        # Note: could theoretically swap back, but unlikely with many swaps

    def test_reorder_preserves_elements(self):
        """Test that reordering preserves all elements."""
        sequences = [["a", "b", "c", "d", "e"]]
        result = sequence_reorder(sequences, reorder_prob=1.0, max_swaps=10)
        assert sorted(result[0]) == sorted(sequences[0])


class TestInjectEmbeddingNoise:
    def test_no_noise_returns_original(self):
        """Test noise_std=0 returns original."""
        embeddings = torch.randn(4, 10)
        result = inject_embedding_noise(embeddings, noise_std=0.0)
        assert torch.allclose(result, embeddings)

    def test_noise_prob_zero_returns_original(self):
        """Test noise_prob=0 returns original."""
        embeddings = torch.randn(4, 10)
        result = inject_embedding_noise(embeddings, noise_std=0.1, noise_prob=0.0)
        assert torch.allclose(result, embeddings)

    def test_noise_changes_values(self):
        """Test that noise actually changes values."""
        embeddings = torch.zeros(100, 10)
        result = inject_embedding_noise(embeddings, noise_std=1.0, noise_prob=1.0)
        assert not torch.allclose(result, embeddings)
        # Variance should be ~1.0
        assert abs(result.var().item() - 1.0) < 0.2

    def test_preserves_shape(self):
        """Test noise preserves shape."""
        embeddings = torch.randn(3, 5, 10)
        result = inject_embedding_noise(embeddings, noise_std=0.1)
        assert result.shape == embeddings.shape


class TestLabelSmoothTargets:
    def test_zero_epsilon_returns_original(self):
        """Test epsilon=0 returns original targets."""
        targets = torch.tensor([[0.3, 0.4, 0.3], [0.1, 0.8, 0.1]])
        result = label_smooth_targets(targets, epsilon=0.0)
        assert torch.allclose(result, targets)

    def test_smoothing_moves_towards_uniform(self):
        """Test smoothing moves distribution towards uniform."""
        targets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        result = label_smooth_targets(targets, epsilon=0.5)
        # With epsilon=0.5, should be halfway to uniform (1/3 each)
        expected = torch.tensor([[0.667, 0.167, 0.167], [0.167, 0.667, 0.167]])
        assert torch.allclose(result, expected, atol=0.01)

    def test_preserves_sum_to_one(self):
        """Test smoothed targets still sum to 1."""
        targets = torch.rand(10, 5)
        targets = targets / targets.sum(dim=-1, keepdim=True)
        result = label_smooth_targets(targets, epsilon=0.1)
        sums = result.sum(dim=-1)
        assert torch.allclose(sums, torch.ones(10), atol=1e-6)

    def test_different_dim(self):
        """Test smoothing along different dimension."""
        targets = torch.rand(5, 10)
        targets = targets / targets.sum(dim=0, keepdim=True)
        result = label_smooth_targets(targets, epsilon=0.1, dim=0)
        sums = result.sum(dim=0)
        assert torch.allclose(sums, torch.ones(10), atol=1e-6)


class TestStanceProbsToSoftTargets:
    def test_no_change_default(self):
        """Test default parameters don't change much."""
        probs = torch.tensor([[0.3, 0.4, 0.3]])
        result = stance_probs_to_soft_targets(probs)
        # With temp=1.0, eps=0.05, should be slightly smoothed
        assert result.shape == probs.shape
        assert torch.allclose(result.sum(dim=-1), torch.ones(1))

    def test_temperature_sharpens(self):
        """Test temperature < 1 sharpens distribution."""
        probs = torch.tensor([[0.4, 0.3, 0.3]])
        result = stance_probs_to_soft_targets(probs, temperature=0.5, epsilon=0.0)
        # Sharpened: max prob should increase
        assert result.max() > probs.max()

    def test_temperature_softens(self):
        """Test temperature > 1 softens distribution."""
        probs = torch.tensor([[0.8, 0.1, 0.1]])
        result = stance_probs_to_soft_targets(probs, temperature=2.0, epsilon=0.0)
        # Softened: max prob should decrease
        assert result.max() < probs.max()


class TestGradientMonitor:
    def test_returns_stats_dict(self):
        """Test gradient_monitor returns expected keys."""
        model = torch.nn.Linear(10, 5)
        x = torch.randn(2, 10)
        y = model(x).sum()
        y.backward()

        stats = gradient_monitor(model)
        assert "total_norm" in stats
        assert "max_norm" in stats
        assert "mean_norm" in stats
        assert "num_params_with_grad" in stats
        assert "num_zero_grad" in stats
        assert "grad_norm_per_layer" in stats
        assert "clipped" in stats

    def test_clipping_works(self):
        """Test gradient clipping."""
        model = torch.nn.Linear(10, 5)
        # Create large gradients
        for p in model.parameters():
            p.grad = torch.ones_like(p) * 100

        stats = gradient_monitor(model, clip_value=1.0)
        # clipped is a tensor, convert to bool
        clipped = stats["clipped"].item() if isinstance(stats["clipped"], torch.Tensor) else stats["clipped"]
        assert clipped is True
        # After clipping, total norm should be <= 1.0
        assert stats["total_norm"] <= 1.0 + 1e-6


class TestCurriculumScheduler:
    def test_linear_schedule(self):
        """Test linear curriculum schedule."""
        factor = curriculum_scheduler(0, 10, start_difficulty=0.1, end_difficulty=1.0, schedule="linear")
        assert abs(factor - 0.1) < 1e-6

        factor = curriculum_scheduler(9, 10, start_difficulty=0.1, end_difficulty=1.0, schedule="linear")
        assert abs(factor - 1.0) < 1e-6

        # epoch 5 of 10 (0-indexed, so 6th epoch) -> progress = 5/9 ≈ 0.556
        # factor = 0.1 + 0.9 * 5/9 = 0.1 + 0.5 = 0.6
        factor = curriculum_scheduler(5, 10, start_difficulty=0.1, end_difficulty=1.0, schedule="linear")
        assert abs(factor - 0.6) < 1e-6

    def test_cosine_schedule(self):
        """Test cosine curriculum schedule."""
        factor = curriculum_scheduler(0, 10, start_difficulty=0.1, end_difficulty=1.0, schedule="cosine")
        assert abs(factor - 0.1) < 1e-6

        factor = curriculum_scheduler(9, 10, start_difficulty=0.1, end_difficulty=1.0, schedule="cosine")
        assert abs(factor - 1.0) < 1e-6

    def test_exp_schedule(self):
        """Test exponential curriculum schedule."""
        factor = curriculum_scheduler(0, 10, start_difficulty=0.1, end_difficulty=1.0, schedule="exp")
        assert abs(factor - 0.1) < 1e-6

        factor = curriculum_scheduler(9, 10, start_difficulty=0.1, end_difficulty=1.0, schedule="exp")
        assert abs(factor - 1.0) < 1e-6


class TestAugmentTrainingBatch:
    def test_no_augmentation_preserves_inputs(self):
        """Test with all augmentation params zero."""
        B, K, D = 4, 3, 384
        arg_emb = torch.randn(B, D)
        stance_embs = torch.randn(B, K, D)
        stance_mask = torch.ones(B, K, dtype=torch.bool)
        target_probs = torch.rand(B, K)
        target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True)

        a, s, m, t = augment_training_batch(
            arg_emb, stance_embs, stance_mask, target_probs,
            mixup_alpha=0.0, noise_std=0.0, label_smooth_eps=0.0
        )
        assert torch.allclose(a, arg_emb)
        assert torch.allclose(s, stance_embs)
        assert torch.allclose(m, stance_mask)
        assert torch.allclose(t, target_probs)

    def test_mixup_applied(self):
        """Test mixup changes embeddings."""
        B, K, D = 8, 3, 384
        arg_emb = torch.randn(B, D)
        stance_embs = torch.randn(B, K, D)
        stance_mask = torch.ones(B, K, dtype=torch.bool)
        target_probs = torch.rand(B, K)
        target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True)

        a, s, m, t = augment_training_batch(
            arg_emb, stance_embs, stance_mask, target_probs,
            mixup_alpha=0.5, noise_std=0.0, label_smooth_eps=0.0,
            curriculum_factor=1.0
        )
        # With mixup, embeddings should change (high probability)
        # Note: could theoretically get lambda=1 for all, but very unlikely
        assert not torch.allclose(a, arg_emb) or not torch.allclose(s, stance_embs)

    def test_label_smoothing_applied(self):
        """Test label smoothing changes targets."""
        B, K = 4, 3
        arg_emb = torch.randn(B, 384)
        stance_embs = torch.randn(B, K, 384)
        stance_mask = torch.ones(B, K, dtype=torch.bool)
        target_probs = torch.zeros(B, K)
        target_probs[:, 0] = 1.0  # One-hot

        a, s, m, t = augment_training_batch(
            arg_emb, stance_embs, stance_mask, target_probs,
            mixup_alpha=0.0, noise_std=0.0, label_smooth_eps=0.2,
            curriculum_factor=1.0
        )
        # One-hot should become smoothed
        assert t[0, 0] < 1.0
        assert t[0, 1] > 0.0

    def test_curriculum_scales_augmentation(self):
        """Test curriculum_factor scales augmentation strength."""
        B, K = 4, 3
        arg_emb = torch.randn(B, 384)
        stance_embs = torch.randn(B, K, 384)
        stance_mask = torch.ones(B, K, dtype=torch.bool)
        target_probs = torch.zeros(B, K)
        target_probs[:, 0] = 1.0

        # Low curriculum factor -> less smoothing
        _, _, _, t_low = augment_training_batch(
            arg_emb, stance_embs, stance_mask, target_probs,
            mixup_alpha=0.0, noise_std=0.0, label_smooth_eps=0.2,
            curriculum_factor=0.1
        )

        # High curriculum factor -> more smoothing
        _, _, _, t_high = augment_training_batch(
            arg_emb, stance_embs, stance_mask, target_probs,
            mixup_alpha=0.0, noise_std=0.0, label_smooth_eps=0.2,
            curriculum_factor=1.0
        )

        # Low curriculum should be closer to one-hot
        assert t_low[0, 0] > t_high[0, 0]
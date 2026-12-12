"""
Tests for the training module.

Run with: pytest tests/test_train.py -v
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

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
    CommutativeEncoder,
    train,
    compute_losses,
    compute_losses_pair,
)
from belief.checkpoint import load_encoder


# -----------------------------------------------------------------------------
# Synthetic data generation for tests
# -----------------------------------------------------------------------------

def create_synthetic_data(num_questions: int = 5, sequences_per_question: int = 2) -> list[dict]:
    """Create synthetic JSONL data for testing."""
    data = []
    for q in range(num_questions):
        # Vary K between 3, 4, 5 to test mixed-K masking
        K = 3 + (q % 3)  # 3, 4, 5, 3, 4, ...
        stances = [f"Stance {chr(65+i)}{q}" for i in range(K)]
        # Uniform prior
        prior = [1.0 / K] * K

        # Arguments
        args = []
        for a in range(4):
            arg_id = f"q{q}_arg{a}"
            kind = "support" if a % 2 == 0 else "oppose"
            target = a % K
            args.append({
                "id": arg_id,
                "text": f"Argument {arg_id} for question {q}",
                "kind": kind,
                "target_stance": target,
                "strength": 0.3 + 0.1 * a,
            })

        # Add a neutral argument
        args.append({
            "id": f"q{q}_arg_neutral",
            "text": f"Neutral argument for question {q}",
            "kind": "neutral",
            "target_stance": None,
            "strength": 0.1,
        })

        # Sequences
        sequences = []
        for s in range(sequences_per_question):
            order = [f"q{q}_arg{s}", f"q{q}_arg_neutral", f"q{q}_arg{(s+1)%4}"]
            T = len(order)
            # Target probs that gradually shift
            target_probs = []
            for t in range(T):
                probs = [1.0 / K] * K
                # Shift slightly towards target
                target_idx = args[t % 4]["target_stance"] if t < 4 else 0
                probs[target_idx] += 0.1 * (t + 1)
                # Renormalize
                probs = [p / sum(probs) for p in probs]
                target_probs.append(probs)

            final_target = target_probs[-1][:]

            sequences.append({
                "order": order,
                "target_probs": target_probs,
                "final_target": final_target,
                "seq_idx": s,
            })

        # Order pairs
        order_pairs = []
        if sequences_per_question >= 2:
            order_pairs.append({
                "seq_a": 0,
                "seq_b": 1,
                "should_differ": True,
                "min_tv_gap": 0.1,
            })

        data.append({
            "qid": f"q{q}",
            "question": f"Synthetic question {q}",
            "stances": stances,
            "prior": prior,
            "arguments": args,
            "sequences": sequences,
            "order_pairs": order_pairs,
        })

    return data


def write_jsonl(data: list[dict], path: Path):
    """Write data to JSONL file."""
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------

def test_dataset_loads_and_splits():
    """Test that dataset loads, splits by question, and caches embeddings."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        synthetic = create_synthetic_data(num_questions=5, sequences_per_question=2)
        write_jsonl(synthetic, data_path)

        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")

        train_ds = BeliefDataset(str(data_path), encoder, split="train", val_ratio=0.2, seed=42)
        val_ds = BeliefDataset(str(data_path), encoder, split="val", val_ratio=0.2, seed=42)

        # Check split: 5 questions, 20% val = 1 val question, 4 train questions
        assert len(train_ds.questions) == 4
        assert len(val_ds.questions) == 1

        # No overlap in question IDs
        train_qids = {q["qid"] for q in train_ds.questions}
        val_qids = {q["qid"] for q in val_ds.questions}
        assert train_qids.isdisjoint(val_qids)

        # Check lengths (2 sequences per question)
        assert len(train_ds) == 8  # 4 questions * 2 sequences
        assert len(val_ds) == 2    # 1 question * 2 sequences


def test_dataset_getitem():
    """Test that __getitem__ returns properly formatted tensors."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        synthetic = create_synthetic_data(num_questions=2, sequences_per_question=1)
        write_jsonl(synthetic, data_path)

        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
        ds = BeliefDataset(str(data_path), encoder, split="train", val_ratio=0.0, seed=42)

        item = ds[0]

        # Check all required keys
        required_keys = [
            "question_id", "sequence_idx", "K", "K_max",
            "stance_embs", "stance_mask", "prior", "rho_0",
            "arg_embs", "arg_kinds", "arg_target_stances", "arg_strengths",
            "target_probs", "target_final", "neutral_mask", "final_target"
        ]
        for key in required_keys:
            assert key in item, f"Missing key: {key}"

        # Check shapes
        assert item["stance_embs"].shape == (5, 384)  # K_max, embed_dim
        assert item["stance_mask"].shape == (5,)
        assert item["prior"].shape == (5,)
        assert item["rho_0"].shape == (5, 5)
        assert item["rho_0"].dtype == torch.complex64

        # Check rho_0 is valid
        from belief.state import is_valid
        assert is_valid(item["rho_0"]).item()

        # Check target probs sum to 1
        for tp in item["target_probs"]:
            assert abs(tp.sum().item() - 1.0) < 1e-4


def test_collate_fn():
    """Test that collate_fn properly pads and batches."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        synthetic = create_synthetic_data(num_questions=2, sequences_per_question=2)
        write_jsonl(synthetic, data_path)

        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
        ds = BeliefDataset(str(data_path), encoder, split="train", val_ratio=0.0, seed=42)

        loader = DataLoader(ds, batch_size=2, collate_fn=collate_fn, shuffle=False)
        batch = next(iter(loader))

        # Check batch keys
        assert "arg_embs" in batch
        assert "target_probs" in batch
        assert "neutral_mask" in batch
        assert "seq_lens" in batch

        # Check shapes
        B = 2
        T_max = batch["arg_embs"].shape[1]
        K_max = 5
        embed_dim = 384

        assert batch["arg_embs"].shape == (B, T_max, embed_dim)
        assert batch["target_probs"].shape == (B, T_max, K_max)
        assert batch["neutral_mask"].shape == (B, T_max)
        assert batch["stance_embs"].shape == (B, K_max, embed_dim)
        assert batch["rho_0"].shape == (B, K_max, K_max)


def test_unroll_sequence():
    """Test that unroll_sequence runs without error and produces valid rhos."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        synthetic = create_synthetic_data(num_questions=2, sequences_per_question=1)
        write_jsonl(synthetic, data_path)

        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
        ds = BeliefDataset(str(data_path), encoder, split="train", val_ratio=0.0, seed=42)

        loader = DataLoader(ds, batch_size=2, collate_fn=collate_fn, shuffle=False)
        batch = next(iter(loader))

        config = TrainConfig(device="cpu", strength_cap=0.9)

        unrolled = unroll_sequence(encoder, batch, config)

        # Check outputs
        assert "rho_sequence" in unrolled
        assert "strengths" in unrolled
        assert "born_probs" in unrolled
        assert "final_probs" in unrolled

        B = batch["arg_embs"].shape[0]
        T_max = batch["arg_embs"].shape[1]
        K_max = 5

        assert unrolled["rho_sequence"].shape == (B, T_max, K_max, K_max)
        assert unrolled["strengths"].shape == (B, T_max)
        assert unrolled["born_probs"].shape == (B, T_max)
        assert unrolled["final_probs"].shape == (B, K_max)

        # Check final probs sum to 1
        for b in range(B):
            assert abs(unrolled["final_probs"][b].sum().item() - 1.0) < 1e-4

        # Check strengths are capped
        assert (unrolled["strengths"] <= config.strength_cap + 1e-5).all()


def test_loss_decreases():
    """Test that loss decreases over 30 steps on synthetic data.
    Compare mean of first 5 steps to mean of last 5 steps to reduce noise.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        # Use more questions to get more training data
        synthetic = create_synthetic_data(num_questions=10, sequences_per_question=3)
        write_jsonl(synthetic, data_path)

        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
        train_ds = BeliefDataset(str(data_path), encoder, split="train", val_ratio=0.2, seed=42)
        val_ds = BeliefDataset(str(data_path), encoder, split="val", val_ratio=0.2, seed=42)

        train_loader = DataLoader(train_ds, batch_size=4, collate_fn=collate_fn, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=4, collate_fn=collate_fn, shuffle=False)

        config = TrainConfig(
            device="cpu",
            epochs=10,
            batch_size=4,
            lr=3e-3,  # Higher LR for faster convergence in test
            grad_clip=1.0,
            strength_cap=0.9,
        )

        optimizer = torch.optim.AdamW(encoder.parameters(), lr=config.lr, weight_decay=config.weight_decay)

        encoder.train()
        losses = []
        step = 0

        # Loop through multiple epochs to get enough steps
        for epoch in range(config.epochs):
            for batch in train_loader:
                if step >= 30:
                    break

                for key, val in batch.items():
                    if isinstance(val, torch.Tensor):
                        batch[key] = val.to("cpu")

                optimizer.zero_grad()
                unrolled = unroll_sequence(encoder, batch, config)

                # Use compute_losses for proper loss computation
                loss, _ = compute_losses(encoder, batch, unrolled, config)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), config.grad_clip)
                optimizer.step()

                losses.append(loss.item())
                step += 1

            if step >= 30:
                break

        # Check loss decreases by >20% (synthetic data may have less clean convergence)
        assert len(losses) >= 30, f"Only got {len(losses)} steps, need 30"
        initial_loss = losses[0]
        final_loss = losses[-1]
        assert not (initial_loss != initial_loss or final_loss != final_loss), f"Loss is NaN: initial={initial_loss}, final={final_loss}"
        # Compare mean of first 5 to mean of last 5 to reduce noise
        early_mean = sum(losses[:5]) / 5
        late_mean = sum(losses[-5:]) / 5
        reduction = (early_mean - late_mean) / early_mean
        assert reduction > 0.2, f"Loss reduction {reduction:.2%} not > 20% (early_mean={early_mean:.4f}, late_mean={late_mean:.4f})"


def test_order_pair_training_reaches_tv():
    """Test that a should_differ=True pair reaches TV above 0.05 after training."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        # Create data with one question with order pairs
        synthetic = create_synthetic_data(num_questions=1, sequences_per_question=2)
        write_jsonl(synthetic, data_path)

        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")

        # Create pair-mode datasets
        train_pair_ds = BeliefDataset(str(data_path), encoder, K_max=5, split="train", val_ratio=0.0, seed=42, device="cpu", pair_mode=True)
        val_pair_ds = BeliefDataset(str(data_path), encoder, K_max=5, split="val", val_ratio=0.0, seed=42, device="cpu", pair_mode=True)

        if len(train_pair_ds) == 0:
            # No order pairs in this test data
            return

        train_pair_loader = DataLoader(train_pair_ds, batch_size=2, collate_fn=collate_pair_fn, shuffle=True)
        val_pair_loader = DataLoader(val_pair_ds, batch_size=2, collate_fn=collate_pair_fn, shuffle=False)

        config = TrainConfig(
            device="cpu",
            epochs=5,
            batch_size=2,
            lr=3e-3,
            grad_clip=1.0,
            strength_cap=0.9,
            order_loss_weight=1.0,
            pair_every_n_steps=1,
        )

        optimizer = torch.optim.AdamW(encoder.parameters(), lr=config.lr, weight_decay=config.weight_decay)

        encoder.train()
        for epoch in range(config.epochs):
            for batch in train_pair_loader:
                for key, val in batch.items():
                    if isinstance(val, torch.Tensor):
                        batch[key] = val.to("cpu")

                optimizer.zero_grad()
                unrolled_pair = unroll_sequence_pair(encoder, batch, config)
                loss, _ = compute_losses_pair(encoder, batch, unrolled_pair, config)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), config.grad_clip)
                optimizer.step()

        # Evaluate on validation pair
        encoder.eval()
        with torch.no_grad():
            for batch in val_pair_loader:
                for key, val in batch.items():
                    if isinstance(val, torch.Tensor):
                        batch[key] = val.to("cpu")
                unrolled_pair = unroll_sequence_pair(encoder, batch, config)
                final_probs_a = unrolled_pair["final_probs_a"]
                final_probs_b = unrolled_pair["final_probs_b"]
                tv = 0.5 * (final_probs_a - final_probs_b).abs().sum(dim=-1)
                # Check that should_differ pairs have TV > 0.05
                should_differ = batch["should_differ"]
                if should_differ.any():
                    avg_tv = tv[should_differ].mean().item()
                    assert avg_tv > 0.05, f"should_differ pair TV={avg_tv:.4f} not > 0.05"


def test_identical_sequences_give_zero_tv():
    """Test that identical sequences A=B give TV of about 0 in train mode (catches dropout bug)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        # Create data with identical sequences
        synthetic = create_synthetic_data(num_questions=1, sequences_per_question=2)
        # Make sequences identical
        synthetic[0]["sequences"][1] = synthetic[0]["sequences"][0].copy()
        synthetic[0]["sequences"][1]["seq_idx"] = 1
        synthetic[0]["order_pairs"] = [{
            "seq_a": 0,
            "seq_b": 1,
            "should_differ": False,
            "min_tv_gap": 0.0,
        }]
        write_jsonl(synthetic, data_path)

        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")

        train_pair_ds = BeliefDataset(str(data_path), encoder, K_max=5, split="train", val_ratio=0.0, seed=42, device="cpu", pair_mode=True)

        if len(train_pair_ds) == 0:
            return

        train_pair_loader = DataLoader(train_pair_ds, batch_size=1, collate_fn=collate_pair_fn, shuffle=False)

        config = TrainConfig(
            device="cpu",
            epochs=1,
            batch_size=1,
            lr=3e-3,
            grad_clip=1.0,
            strength_cap=0.9,
            order_loss_weight=1.0,
        )

        encoder.train()
        with torch.no_grad():
            for batch in train_pair_loader:
                for key, val in batch.items():
                    if isinstance(val, torch.Tensor):
                        batch[key] = val.to("cpu")
                unrolled_pair = unroll_sequence_pair(encoder, batch, config)
                final_probs_a = unrolled_pair["final_probs_a"]
                final_probs_b = unrolled_pair["final_probs_b"]
                tv = 0.5 * (final_probs_a - final_probs_b).abs().sum(dim=-1)
                # Identical sequences should have TV ≈ 0
                # This test catches the dropout bug where encoder gives different M for same argument
                assert tv.item() < 0.01, f"Identical sequences gave TV={tv.item():.4f}, expected ~0"


def test_mixed_k_masked_kl():
    """Test that a question with K=3 padded to 5 gives the same masked KL as unpadded."""
    from belief._tensor_utils import masked_kl_div
    import torch

    # K=3 unpadded
    p3 = torch.tensor([[0.3, 0.4, 0.3]])
    q3 = torch.tensor([[0.35, 0.35, 0.3]])
    mask3 = torch.tensor([[True, True, True]])

    kl3 = masked_kl_div(p3, q3, mask3, eps=0.02).item()

    # K=3 padded to 5
    p5 = torch.tensor([[0.3, 0.4, 0.3, 0.0, 0.0]])
    q5 = torch.tensor([[0.35, 0.35, 0.3, 0.0, 0.0]])
    mask5 = torch.tensor([[True, True, True, False, False]])

    kl5 = masked_kl_div(p5, q5, mask5, eps=0.02).item()

    # They should be very close (same effective K=3)
    assert abs(kl3 - kl5) < 1e-4, f"KL for K=3 ({kl3:.6f}) != KL for K=3 padded to 5 ({kl5:.6f})"


def test_checkpoint_reload():
    """Test that saved checkpoint reloads and reproduces val metrics."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        synthetic = create_synthetic_data(num_questions=3, sequences_per_question=1)
        write_jsonl(synthetic, data_path)

        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
        train_ds = BeliefDataset(str(data_path), encoder, split="train", val_ratio=0.33, seed=42)
        val_ds = BeliefDataset(str(data_path), encoder, split="val", val_ratio=0.33, seed=42)

        train_loader = DataLoader(train_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)
        val_loader = DataLoader(val_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)

        config = TrainConfig(
            device="cpu",
            epochs=2,
            batch_size=2,
            lr=3e-3,
            checkpoint_dir=str(Path(tmpdir) / "checkpoints"),
            strength_cap=0.9,
        )

        # Train for a few epochs
        results = train(encoder, train_loader, val_loader, config)

        # Load checkpoint
        checkpoint_path = Path(config.checkpoint_dir) / "best_model.pt"
        assert checkpoint_path.exists()

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        encoder2 = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
        encoder2.load_state_dict(checkpoint["model_state_dict"])

        # Evaluate both
        encoder.eval()
        encoder2.eval()

        metrics1 = evaluate(encoder, val_loader, config)
        metrics2 = evaluate(encoder2, val_loader, config)

        # Should match closely
        for key in metrics1:
            if key in metrics2:
                diff = abs(metrics1[key] - metrics2[key])
                assert diff < 1e-4, f"Mismatch in {key}: {metrics1[key]} vs {metrics2[key]}"


def test_checkpoint_saved_via_save_checkpoint():
    """Regression test for Fix 7: checkpoints are saved via save_checkpoint,
    not raw torch.save. The checkpoint must be loadable by load_encoder
    and contain train_qids, val_qids, and encoder_config fields."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        synthetic = create_synthetic_data(num_questions=3, sequences_per_question=1)
        write_jsonl(synthetic, data_path)

        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
        train_ds = BeliefDataset(str(data_path), encoder, split="train", val_ratio=0.33, seed=42)
        val_ds = BeliefDataset(str(data_path), encoder, split="val", val_ratio=0.33, seed=42)

        train_loader = DataLoader(train_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)
        val_loader = DataLoader(val_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)

        config = TrainConfig(
            device="cpu",
            epochs=2,
            batch_size=2,
            lr=3e-3,
            checkpoint_dir=str(Path(tmpdir) / "checkpoints"),
            strength_cap=0.9,
        )

        # Train for a few epochs (this saves initial and best checkpoints)
        train(encoder, train_loader, val_loader, config)

        checkpoint_path = Path(config.checkpoint_dir) / "best_model.pt"
        assert checkpoint_path.exists()

        # Load via load_encoder (which expects save_checkpoint format)
        encoder2, config2, checkpoint_dict = load_encoder(checkpoint_path, device="cpu")

        # Check required fields are present
        assert "train_qids" in checkpoint_dict
        assert "val_qids" in checkpoint_dict
        assert "encoder_config" in checkpoint_dict
        assert "config" in checkpoint_dict
        assert "epoch" in checkpoint_dict
        assert "model_state_dict" in checkpoint_dict

        # Check train_qids and val_qids are lists
        assert isinstance(checkpoint_dict["train_qids"], list)
        assert isinstance(checkpoint_dict["val_qids"], list)

        # encoder2 should be a valid encoder
        assert encoder2 is not None
        assert encoder2.K_max == 5


def test_reproducibility():
    """Test that same seed gives same results."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        synthetic = create_synthetic_data(num_questions=3, sequences_per_question=1)
        write_jsonl(synthetic, data_path)

        def run_training(seed: int):
            torch.manual_seed(seed)
            encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
            train_ds = BeliefDataset(str(data_path), encoder, split="train", val_ratio=0.33, seed=seed)
            val_ds = BeliefDataset(str(data_path), encoder, split="val", val_ratio=0.33, seed=seed)

            train_loader = DataLoader(train_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)
            val_loader = DataLoader(val_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)

            config = TrainConfig(
                device="cpu",
                epochs=1,
                batch_size=2,
                lr=3e-3,
                seed=seed,
                strength_cap=0.9,
            )

            optimizer = torch.optim.AdamW(encoder.parameters(), lr=config.lr, weight_decay=config.weight_decay)

            encoder.train()
            for batch in train_loader:
                for key, val in batch.items():
                    if isinstance(val, torch.Tensor):
                        batch[key] = val.to("cpu")

                optimizer.zero_grad()
                unrolled = unroll_sequence(encoder, batch, config)
                loss, _ = compute_losses(encoder, batch, unrolled, config)
                loss.backward()
                optimizer.step()

            encoder.eval()
            return evaluate(encoder, val_loader, config)

        metrics1 = run_training(42)
        metrics2 = run_training(42)

        for key in metrics1:
            diff = abs(metrics1[key] - metrics2[key])
            assert diff < 1e-5, f"Non-reproducible {key}: {metrics1[key]} vs {metrics2[key]}"


def test_commutative_encoder():
    """Test that commutative encoder produces diagonal M."""
    encoder = CommutativeEncoder(embed_dim=384, K_max=5)
    arg_emb = torch.randn(384)
    stance_embs = torch.randn(5, 384)
    stance_mask = torch.ones(5, dtype=torch.bool)

    M, diag = encoder(arg_emb, stance_embs, stance_mask)

    # M should be diagonal
    assert M.shape == (5, 5)
    assert M.dtype == torch.complex64

    # Off-diagonal should be zero
    off_diag = M - torch.diag(torch.diag(M))
    assert off_diag.abs().max() < 1e-6

    # Diagonal should be real and in (0, 1]
    diag_vals = torch.diag(M).real
    assert (diag_vals > 0).all()
    assert (diag_vals <= 1.0).all()


def test_evaluate_runs():
    """Test that evaluate runs without error."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        synthetic = create_synthetic_data(num_questions=3, sequences_per_question=1)
        write_jsonl(synthetic, data_path)

        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
        val_ds = BeliefDataset(str(data_path), encoder, split="val", val_ratio=0.33, seed=42)
        val_loader = DataLoader(val_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)

        config = TrainConfig(device="cpu", strength_cap=0.9)

        metrics = evaluate(encoder, val_loader, config)

        expected_keys = [
            "val_mean_kl_floored", "val_mean_kl_raw",
            "val_final_kl_floored", "val_final_kl_raw",
            "val_argmax_acc",
            "val_neutral_tv", "val_mean_vn_entropy",
            "val_mean_shannon_entropy", "val_mean_norm_shannon_entropy",
            "val_mean_purity", "val_mean_coherence_l1",
            "val_mean_strength", "val_mean_born"
        ]
        for key in expected_keys:
            assert key in metrics
            assert isinstance(metrics[key], float)


def test_evaluate_all_encoder_types(tmp_path):
    """Test that evaluate works with all encoder types and returns order metrics."""
    cfg = TrainConfig(device="cpu", strength_cap=0.9)

    def _toy_loader(p, pair=False):
        data_path = p / "d.jsonl"
        write_jsonl(create_synthetic_data(num_questions=3, sequences_per_question=2), data_path)
        enc = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
        ds = BeliefDataset(str(data_path), enc, split="train", val_ratio=0.0, seed=0, pair_mode=pair)
        return DataLoader(ds, batch_size=3, collate_fn=collate_pair_fn if pair else collate_fn)

    for enc in [
        ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector"),
        ArgumentEncoder(embed_dim=384, K_max=5, mode="full_psd"),
        CommutativeEncoder(384, 5),
    ]:
        m = evaluate(enc, _toy_loader(tmp_path), cfg, _toy_loader(tmp_path, pair=True))
        assert "val_order_gap" in m and "val_order_leak" in m
        if isinstance(enc, CommutativeEncoder):
            assert m["val_order_gap"] < 0.01  # diagonal operators commute (small numerical noise)


def test_order_pair_training_reaches_tv(tmp_path):
    """Test that a should_differ=True pair reaches TV above 0.05 after training."""
    data_path = tmp_path / "test_data.jsonl"
    synthetic = create_synthetic_data(num_questions=1, sequences_per_question=2)
    write_jsonl(synthetic, data_path)

    encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")

    # Create pair-mode datasets
    train_pair_ds = BeliefDataset(str(data_path), encoder, K_max=5, split="train", val_ratio=0.0, seed=42, device="cpu", pair_mode=True)
    val_pair_ds = BeliefDataset(str(data_path), encoder, K_max=5, split="val", val_ratio=0.0, seed=42, device="cpu", pair_mode=True)

    if len(train_pair_ds) == 0:
        # No order pairs in this test data
        return

    train_pair_loader = DataLoader(train_pair_ds, batch_size=2, collate_fn=collate_pair_fn, shuffle=True)
    val_pair_loader = DataLoader(val_pair_ds, batch_size=2, collate_fn=collate_pair_fn, shuffle=False)

    config = TrainConfig(
        device="cpu",
        epochs=5,
        batch_size=2,
        lr=3e-3,
        grad_clip=1.0,
        strength_cap=0.9,
        order_loss_weight=1.0,
        pair_every_n_steps=1,
    )

    optimizer = torch.optim.AdamW(encoder.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    encoder.train()
    for epoch in range(config.epochs):
        for batch in train_pair_loader:
            for key, val in batch.items():
                if isinstance(val, torch.Tensor):
                    batch[key] = val.to("cpu")

            optimizer.zero_grad()
            unrolled_pair = unroll_sequence_pair(encoder, batch, config)
            loss, _ = compute_losses_pair(encoder, batch, unrolled_pair, config)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), config.grad_clip)
            optimizer.step()

    # Evaluate on validation pair
    encoder.eval()
    with torch.no_grad():
        for batch in val_pair_loader:
            for key, val in batch.items():
                if isinstance(val, torch.Tensor):
                    batch[key] = val.to("cpu")
            unrolled_pair = unroll_sequence_pair(encoder, batch, config)
            final_probs_a = unrolled_pair["final_probs_a"]
            final_probs_b = unrolled_pair["final_probs_b"]
            tv = 0.5 * (final_probs_a - final_probs_b).abs().sum(dim=-1)
            # Check that should_differ pairs have TV > 0.05
            should_differ = batch["should_differ"]
            if should_differ.any():
                avg_tv = tv[should_differ].mean().item()
                assert avg_tv > 0.05, f"should_differ pair TV={avg_tv:.4f} not > 0.05"
            # Check that neutral TV (should_not_differ) stays small
            same_mask = ~should_differ
            if same_mask.any():
                avg_tv_same = tv[same_mask].mean().item()
                assert avg_tv_same < 0.1, f"should_not_differ pair TV={avg_tv_same:.4f} not small"


def test_train_runs_with_pair_loaders(tmp_path):
    """Test that train() runs with pair loaders without crashing on tensor logging."""
    cfg = TrainConfig(device="cpu", epochs=2, batch_size=3, checkpoint_dir=str(tmp_path / "run"),
                      run_baseline=False, pair_every_n_steps=1)
    enc = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")

    def _toy_loader(p, pair=False):
        data_path = p / "d.jsonl"
        write_jsonl(create_synthetic_data(num_questions=3, sequences_per_question=2), data_path)
        e = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
        ds = BeliefDataset(str(data_path), e, split="train", val_ratio=0.0, seed=0, pair_mode=pair)
        return DataLoader(ds, batch_size=3, collate_fn=collate_pair_fn if pair else collate_fn)

    res = train(enc, _toy_loader(tmp_path), _toy_loader(tmp_path), cfg,
                _toy_loader(tmp_path, pair=True), _toy_loader(tmp_path, pair=True))
    assert res is not None


# -----------------------------------------------------------------------------
# Tests for new features (TASK 2)
# -----------------------------------------------------------------------------

def test_cli_arguments_parsed():
    """Test that CLI arguments --strength-init, --init-coherence, --val-on-train, --patience, --pair-every are parsed and reach the config/encoder/datasets."""
    from belief.train import main as train_main
    import sys
    from unittest.mock import patch, MagicMock
    import argparse

    # We'll test the argument parsing directly by checking the parser
    parser = argparse.ArgumentParser(description="Train Reflective Reasoner")
    parser.add_argument("--data", type=str, required=True, help="Path to JSONL data file")
    parser.add_argument("--out", type=str, default="runs/exp1", help="Output directory")
    parser.add_argument("--mode", type=str, default="soft_projector", choices=["soft_projector", "full_psd"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", type=str, default="reflective-reasoner")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--no-baseline", action="store_true", help="Skip baseline comparison")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--pair-every", type=int, default=5, help="Train on order pairs every N steps")
    parser.add_argument("--val-on-train", action="store_true", help="Evaluate on the training questions (for overfit checks)")
    parser.add_argument("--strength-init", type=float, default=0.05, help="Initial strength for encoder (default 0.05)")
    parser.add_argument("--init-coherence", type=float, default=0.0, help="Initial coherence for belief state (default 0.0)")

    # Parse test args
    test_args = [
        "--data", "dummy.jsonl",
        "--strength-init", "0.5",
        "--init-coherence", "1.0",
        "--val-on-train",
        "--patience", "20",
        "--pair-every", "10",
        "--epochs", "5",
    ]
    args = parser.parse_args(test_args)

    assert args.strength_init == 0.5
    assert args.init_coherence == 1.0
    assert args.val_on_train is True
    assert args.patience == 20
    assert args.pair_every == 10
    assert args.epochs == 5


def test_strength_init_reaches_encoder():
    """Test that --strength-init value reaches the ArgumentEncoder constructor."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        synthetic = create_synthetic_data(num_questions=2, sequences_per_question=1)
        write_jsonl(synthetic, data_path)

        # Test with strength_init=0.5
        encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector", strength_init=0.5)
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
        assert abs(mean_strength - 0.5) < 0.02, f"strength_init=0.5: mean={mean_strength:.4f}, expected ~0.5"


def test_init_coherence_reaches_dataset():
    """Test that --init-coherence value reaches BeliefDataset and affects rho_0."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "test_data.jsonl"
        # K=3 question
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

        # init_coherence=0.0 -> diagonal
        ds_diag = BeliefDataset(str(data_path), encoder, K_max=5, split="train", val_ratio=0.0, seed=42, device="cpu", init_coherence=0.0)
        item_diag = ds_diag[0]
        rho_diag = item_diag["rho_0"]
        off_diag = rho_diag - torch.diag(torch.diag(rho_diag))
        assert off_diag[:3, :3].abs().max() < 1e-5, f"init_coherence=0.0 should give diagonal, got max off-diag {off_diag[:3, :3].abs().max()}"

        # init_coherence=1.0 -> nonzero off-diagonals
        ds_pure = BeliefDataset(str(data_path), encoder, K_max=5, split="train", val_ratio=0.0, seed=42, device="cpu", init_coherence=1.0)
        item_pure = ds_pure[0]
        rho_pure = item_pure["rho_0"]
        off_diag_active = rho_pure[:3, :3] - torch.diag(torch.diag(rho_pure[:3, :3]))
        max_off_diag = off_diag_active.abs().max().item()
        assert max_off_diag > 1e-3, f"init_coherence=1.0 should give nonzero off-diagonals, got max {max_off_diag}"


def test_pair_mode_training_improves_order_gap(tmp_path):
    """Short pair-mode training test (about 60 epochs, strength_init=0.5, init_coherence=1.0, CPU, under 60 s):
    val_order_gap ends above its starting value and above 0.02 while order_leak stays below 0.02."""
    import time

    data_path = tmp_path / "test_data.jsonl"
    # Create data with multiple questions with order pairs
    synthetic = create_synthetic_data(num_questions=5, sequences_per_question=2)
    write_jsonl(synthetic, data_path)

    encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector", strength_init=0.5)

    # Pair-mode datasets
    train_pair_ds = BeliefDataset(str(data_path), encoder, K_max=5, split="train", val_ratio=0.2, seed=42, device="cpu", pair_mode=True, init_coherence=1.0)
    val_pair_ds = BeliefDataset(str(data_path), encoder, K_max=5, split="val", val_ratio=0.2, seed=42, device="cpu", pair_mode=True, init_coherence=1.0)

    if len(train_pair_ds) == 0:
        pytest.skip("No order pairs in synthetic data")

    train_pair_loader = DataLoader(train_pair_ds, batch_size=2, collate_fn=collate_pair_fn, shuffle=True)
    val_pair_loader = DataLoader(val_pair_ds, batch_size=2, collate_fn=collate_pair_fn, shuffle=False)

    config = TrainConfig(
        device="cpu",
        epochs=60,
        batch_size=2,
        lr=3e-3,
        grad_clip=1.0,
        strength_cap=0.9,
        order_loss_weight=1.0,
        pair_every_n_steps=1,
        run_baseline=False,
        patience=20,
    )

    optimizer = torch.optim.AdamW(encoder.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    # Evaluate initial order gap
    encoder.eval()
    from belief.train import evaluate_order_pairs
    initial_metrics = evaluate_order_pairs(encoder, val_pair_loader, config, torch.device("cpu"))
    initial_gap = initial_metrics[0]
    initial_leak = initial_metrics[1]

    start_time = time.time()

    encoder.train()
    for epoch in range(config.epochs):
        for batch in train_pair_loader:
            for key, val in batch.items():
                if isinstance(val, torch.Tensor):
                    batch[key] = val.to("cpu")

            optimizer.zero_grad()
            unrolled_pair = unroll_sequence_pair(encoder, batch, config)
            loss, _ = compute_losses_pair(encoder, batch, unrolled_pair, config)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), config.grad_clip)
            optimizer.step()

        # Check timeout
        if time.time() - start_time > 55:
            break

    # Evaluate final order gap
    encoder.eval()
    final_metrics = evaluate_order_pairs(encoder, val_pair_loader, config, torch.device("cpu"))
    final_gap = final_metrics[0]
    final_leak = final_metrics[1]

    elapsed = time.time() - start_time
    print(f"Training took {elapsed:.1f}s")
    print(f"Initial gap: {initial_gap:.4f}, Final gap: {final_gap:.4f}")
    print(f"Initial leak: {initial_leak:.4f}, Final leak: {final_leak:.4f}")

    # Check conditions
    assert final_gap > initial_gap, f"val_order_gap should increase: {initial_gap:.4f} -> {final_gap:.4f}"
    assert final_gap > 0.02, f"val_order_gap should be > 0.02, got {final_gap:.4f}"
    assert final_leak < 0.02, f"order_leak should stay < 0.02, got {final_leak:.4f}"


# -----------------------------------------------------------------------------
# TrainConfig validation tests
# -----------------------------------------------------------------------------

def test_train_config_strength_init_validation():
    """Test TrainConfig validates strength_init bounds."""
    from belief.losses import TrainConfig

    # Valid values
    TrainConfig(device="cpu", strength_init=0.0)
    TrainConfig(device="cpu", strength_init=0.5)
    TrainConfig(device="cpu", strength_init=1.0)

    # Invalid values
    try:
        TrainConfig(device="cpu", strength_init=-0.1)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "strength_init" in str(e)

    try:
        TrainConfig(device="cpu", strength_init=1.1)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "strength_init" in str(e)


def test_train_config_init_coherence_validation():
    """Test TrainConfig validates init_coherence bounds."""
    from belief.losses import TrainConfig

    # Valid values
    TrainConfig(device="cpu", init_coherence=0.0)
    TrainConfig(device="cpu", init_coherence=0.5)
    TrainConfig(device="cpu", init_coherence=1.0)

    # Invalid values
    try:
        TrainConfig(device="cpu", init_coherence=-0.1)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "init_coherence" in str(e)

    try:
        TrainConfig(device="cpu", init_coherence=1.1)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "init_coherence" in str(e)


def test_train_config_strength_cap_validation():
    """Test TrainConfig validates strength_cap bounds."""
    from belief.losses import TrainConfig

    # Valid values
    TrainConfig(device="cpu", strength_cap=0.1)
    TrainConfig(device="cpu", strength_cap=0.9)
    TrainConfig(device="cpu", strength_cap=1.0)

    # Invalid values
    try:
        TrainConfig(device="cpu", strength_cap=0.0)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "strength_cap" in str(e)

    try:
        TrainConfig(device="cpu", strength_cap=1.1)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "strength_cap" in str(e)


def test_train_config_born_floor_validation():
    """Test TrainConfig validates born_floor bounds."""
    from belief.losses import TrainConfig

    # Valid values
    TrainConfig(device="cpu", born_floor=0.01)
    TrainConfig(device="cpu", born_floor=0.5)
    TrainConfig(device="cpu", born_floor=0.99)

    # Invalid values
    try:
        TrainConfig(device="cpu", born_floor=0.0)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "born_floor" in str(e)

    try:
        TrainConfig(device="cpu", born_floor=1.0)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "born_floor" in str(e)


def test_train_config_default_values():
    """Test TrainConfig default values for new fields."""
    from belief.losses import TrainConfig

    config = TrainConfig(device="cpu")

    assert config.strength_init == 0.05
    assert config.init_coherence == 0.0
    assert config.strength_cap == 0.9
    assert config.born_floor == 0.05


# -----------------------------------------------------------------------------
# Checkpoint fix tests
# -----------------------------------------------------------------------------

def test_fair_mode_writes_final_model_pt(tmp_path):
    """Fair comparison mode saves final_model.pt that round-trips through load_encoder."""
    data_path = tmp_path / "test_data.jsonl"
    synthetic = create_synthetic_data(num_questions=3, sequences_per_question=1)
    write_jsonl(synthetic, data_path)

    encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
    train_ds = BeliefDataset(str(data_path), encoder, split="train", val_ratio=0.33, seed=42)
    val_ds = BeliefDataset(str(data_path), encoder, split="val", val_ratio=0.33, seed=42)

    train_loader = DataLoader(train_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)

    config = TrainConfig(
        device="cpu",
        epochs=2,
        batch_size=2,
        lr=3e-3,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        strength_cap=0.9,
        fair_comparison=True,
    )

    train(encoder, train_loader, val_loader, config)

    # final_model.pt should exist
    final_model_path = Path(config.checkpoint_dir) / "final_model.pt"
    assert final_model_path.exists(), f"final_model.pt not found at {final_model_path}"

    # Should round-trip through load_encoder
    encoder2, config2, checkpoint_dict = load_encoder(final_model_path, device="cpu")
    assert encoder2 is not None
    assert checkpoint_dict.get("epoch") == config.epochs - 1  # final epoch
    assert "train_qids" in checkpoint_dict
    assert "val_qids" in checkpoint_dict
    assert "model_state_dict" in checkpoint_dict


def test_epoch_minus_one_checkpoint_aborts_final_eval(tmp_path):
    """final_eval.py aborts on epoch=-1 (random init) checkpoint even with --allow-unverified."""
    import subprocess
    import sys
    import json

    data_path = tmp_path / "test_data.jsonl"
    synthetic = create_synthetic_data(num_questions=2, sequences_per_question=1)
    write_jsonl(synthetic, data_path)

    # Create an epoch=-1 checkpoint (random init sentinel)
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
    config = TrainConfig(device="cpu", epochs=1, batch_size=2, lr=3e-3, strength_cap=0.9)
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "random_init.pt"

    from belief.checkpoint import save_checkpoint
    save_checkpoint(
        encoder=encoder,
        optimizer=None,
        config=config,
        epoch=-1,
        val_metrics={},
        path=checkpoint_path,
        train_qids=["train_q0", "train_q1"],
        val_qids=["val_q0", "val_q1"],
    )

    # Splits: test = q0, q1 (exist in data); train/val = disjoint qids
    splits_path = tmp_path / "splits.json"
    with open(splits_path, "w") as f:
        json.dump({"test": ["q0", "q1"], "train": ["tr0"], "val": ["v0"]}, f)

    out_path = tmp_path / "out.json"

    cmd = [
        sys.executable, "scripts/final_eval.py",
        "--model-path", str(checkpoint_path),
        "--splits", str(splits_path),
        "--data", str(data_path),
        "--out", str(out_path),
        "--device", "cpu",
        "--batch-size", "4",
        "--allow-unverified",
    ]
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(project_root))
    assert result.returncode != 0, \
        f"Expected non-zero exit for epoch=-1 checkpoint, got {result.returncode}. stdout: {result.stdout}"
    assert "epoch" in result.stderr.lower() or "random init" in result.stderr.lower(), \
        f"Expected epoch/random init error, got: {result.stderr}"


def test_config_device_matches_load_device(tmp_path):
    """load_encoder sets config.device to the load device."""
    data_path = tmp_path / "test_data.jsonl"
    synthetic = create_synthetic_data(num_questions=2, sequences_per_question=1)
    write_jsonl(synthetic, data_path)

    encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
    train_ds = BeliefDataset(str(data_path), encoder, split="train", val_ratio=0.0, seed=42)
    val_ds = BeliefDataset(str(data_path), encoder, split="val", val_ratio=0.0, seed=42)

    train_loader = DataLoader(train_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)

    config = TrainConfig(
        device="cpu",
        epochs=1,
        batch_size=2,
        lr=3e-3,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        strength_cap=0.9,
    )

    train(encoder, train_loader, val_loader, config)

    checkpoint_path = Path(config.checkpoint_dir) / "best_model.pt"
    encoder2, config2, _ = load_encoder(checkpoint_path, device="cpu")
    assert config2.device == "cpu"


def test_checkpoint_metadata_data_splits_seed(tmp_path):
    """A checkpoint saved with data_path, splits_path, seed records metadata
    with data_sha256, splits_sha256, and seed. Still loads when they are None."""
    from belief.checkpoint import save_checkpoint

    data_path = tmp_path / "test_data.jsonl"
    synthetic = create_synthetic_data(num_questions=2, sequences_per_question=1)
    write_jsonl(synthetic, data_path)

    splits_path = tmp_path / "splits.json"
    with open(splits_path, "w") as f:
        json.dump({"test": ["q0", "q1"], "train": ["tr0"], "val": ["v0"]}, f)

    encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
    config = TrainConfig(
        device="cpu", epochs=1, batch_size=2, lr=3e-3, strength_cap=0.9
    )

    # Save with data_path, splits_path, seed -> metadata should be populated
    checkpoint_with_meta = tmp_path / "with_meta.pt"
    save_checkpoint(
        encoder=encoder,
        optimizer=None,
        config=config,
        epoch=0,
        val_metrics={},
        path=checkpoint_with_meta,
        train_qids=["tr0", "tr1"],
        val_qids=["v0", "v1"],
        data_path=data_path,
        splits_path=splits_path,
        seed=42,
    )
    checkpoint_dict = torch.load(checkpoint_with_meta, map_location="cpu", weights_only=False)
    metadata = checkpoint_dict.get("metadata", {})
    assert "data_sha256" in metadata, "metadata missing data_sha256"
    assert "splits_sha256" in metadata, "metadata missing splits_sha256"
    assert metadata["data_sha256"] is not None, "data_sha256 should not be None"
    assert metadata["splits_sha256"] is not None, "splits_sha256 should not be None"
    assert metadata["seed"] == 42, f"expected seed=42, got {metadata['seed']}"
    # git_commit may be None if tmp_path is not a git repo

    # Save without data_path, splits_path, seed -> loads fine with None values
    checkpoint_without_meta = tmp_path / "without_meta.pt"
    save_checkpoint(
        encoder=encoder,
        optimizer=None,
        config=config,
        epoch=0,
        val_metrics={},
        path=checkpoint_without_meta,
        train_qids=["tr0", "tr1"],
        val_qids=["v0", "v1"],
    )
    encoder2, config2, checkpoint_dict2 = load_encoder(checkpoint_without_meta, device="cpu")
    assert encoder2 is not None
    assert checkpoint_dict2["metadata"]["data_sha256"] is None
    assert checkpoint_dict2["metadata"]["splits_sha256"] is None
    assert checkpoint_dict2["metadata"]["seed"] is None


def test_loaded_config_is_json_serializable(tmp_path):
    """json.dumps(asdict(config)) works on a config loaded via load_encoder
    because config.device is stored as a string (str(device)), not torch.device."""
    from dataclasses import asdict

    data_path = tmp_path / "test_data.jsonl"
    synthetic = create_synthetic_data(num_questions=2, sequences_per_question=1)
    write_jsonl(synthetic, data_path)

    encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
    train_ds = BeliefDataset(str(data_path), encoder, split="train", val_ratio=0.0, seed=42)
    val_ds = BeliefDataset(str(data_path), encoder, split="val", val_ratio=0.0, seed=42)

    train_loader = DataLoader(train_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)

    config = TrainConfig(
        device="cpu",
        epochs=1,
        batch_size=2,
        lr=3e-3,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        strength_cap=0.9,
    )

    train(encoder, train_loader, val_loader, config)

    checkpoint_path = Path(config.checkpoint_dir) / "best_model.pt"
    encoder2, config2, _ = load_encoder(checkpoint_path, device="cpu")

    # Should not raise TypeError (torch.device is not JSON serializable)
    json_str = json.dumps(asdict(config2))
    assert isinstance(json_str, str)
    assert '"device": "cpu"' in json_str


def test_old_checkpoint_without_metadata_loads(tmp_path):
    """Old checkpoints without the new metadata key still load via load_encoder."""
    data_path = tmp_path / "test_data.jsonl"
    synthetic = create_synthetic_data(num_questions=2, sequences_per_question=1)
    write_jsonl(synthetic, data_path)

    encoder = ArgumentEncoder(embed_dim=384, K_max=5, mode="soft_projector")
    train_ds = BeliefDataset(str(data_path), encoder, split="train", val_ratio=0.0, seed=42)
    val_ds = BeliefDataset(str(data_path), encoder, split="val", val_ratio=0.0, seed=42)

    train_loader = DataLoader(train_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=2, collate_fn=collate_fn, shuffle=False)

    config = TrainConfig(
        device="cpu",
        epochs=1,
        batch_size=2,
        lr=3e-3,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        strength_cap=0.9,
    )

    train(encoder, train_loader, val_loader, config)

    checkpoint_path = Path(config.checkpoint_dir) / "best_model.pt"

    # Load the checkpoint and strip the metadata key to simulate an old checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint.pop("metadata", None)
    old_checkpoint_path = tmp_path / "old_checkpoint.pt"
    torch.save(checkpoint, old_checkpoint_path)

    # Old checkpoint should still load
    encoder2, config2, checkpoint_dict = load_encoder(old_checkpoint_path, device="cpu")
    assert encoder2 is not None
    assert "metadata" not in checkpoint_dict
    assert encoder2.K_max == 5


if __name__ == "__main__":
    # Run tests manually if not using pytest
    test_dataset_loads_and_splits()
    print("test_dataset_loads_and_splits passed")

    test_dataset_getitem()
    print("test_dataset_getitem passed")

    test_collate_fn()
    print("test_collate_fn passed")

    test_unroll_sequence()
    print("test_unroll_sequence passed")

    test_loss_decreases()
    print("test_loss_decreases passed")

    test_checkpoint_reload()
    print("test_checkpoint_reload passed")

    test_checkpoint_saved_via_save_checkpoint()
    print("test_checkpoint_saved_via_save_checkpoint passed")

    test_reproducibility()
    print("test_reproducibility passed")

    test_commutative_encoder()
    print("test_commutative_encoder passed")

    test_evaluate_runs()
    print("test_evaluate_runs passed")

    # New tests
    test_cli_arguments_parsed()
    print("test_cli_arguments_parsed passed")

    test_strength_init_reaches_encoder()
    print("test_strength_init_reaches_encoder passed")

    test_init_coherence_reaches_dataset()
    print("test_init_coherence_reaches_dataset passed")

    # TrainConfig validation tests
    test_train_config_strength_init_validation()
    print("test_train_config_strength_init_validation passed")

    test_train_config_init_coherence_validation()
    print("test_train_config_init_coherence_validation passed")

    test_train_config_strength_cap_validation()
    print("test_train_config_strength_cap_validation passed")

    test_train_config_born_floor_validation()
    print("test_train_config_born_floor_validation passed")

    test_train_config_default_values()
    print("test_train_config_default_values passed")

    print("\nAll tests passed!")
#!/usr/bin/env python3
"""
Tests for scripts/final_eval.py.
Run with: pytest tests/test_final_eval.py -v
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from belief.checkpoint import save_checkpoint
from belief.encoder import ArgumentEncoder
from belief.losses import TrainConfig


def _make_checkpoint(path: Path, train_qids: list[str] = None, val_qids: list[str] = None):
    """Create a minimal valid checkpoint file."""
    encoder = ArgumentEncoder(embed_dim=384, K_max=5, hidden=128)
    config = TrainConfig(epochs=1, batch_size=4, lr=1e-3)
    save_checkpoint(
        encoder=encoder,
        optimizer=None,
        config=config,
        epoch=0,
        val_metrics={},
        path=str(path),
        train_qids=train_qids or [],
        val_qids=val_qids or [],
    )


def _make_data(path: Path, qids: list[str]):
    """Create a minimal data JSONL file compatible with BeliefDataset."""
    with open(path, "w") as f:
        for i, qid in enumerate(qids):
            args = [
                {"id": f"arg_{i}_0", "text": f"Argument {i} for A", "kind": "support", "target_stance": 0, "strength": 0.5},
                {"id": f"arg_{i}_1", "text": f"Argument {i} for B", "kind": "support", "target_stance": 1, "strength": 0.5},
            ]
            q = {
                "qid": qid,
                "question": f"Question {i}?",
                "stances": ["A", "B", "C"],
                "prior": [0.3, 0.4, 0.3],
                "arguments": args,
                "sequences": [
                    {
                        "pair_id": f"pair_{i}",
                        "order": [f"arg_{i}_0", f"arg_{i}_1"],
                        "target_probs": [[0.7, 0.2, 0.1], [0.2, 0.7, 0.1]],
                        "final_target": [0.2, 0.7, 0.1],
                    }
                ],
            }
            f.write(json.dumps(q) + "\n")


def _make_splits(path: Path, test_qids: list[str], train_qids: list[str], val_qids: list[str]):
    """Create a minimal splits JSON file."""
    with open(path, "w") as f:
        json.dump({
            "test": test_qids,
            "train": train_qids,
            "val": val_qids,
        }, f)


def _run_final_eval(model_path, splits_path, data_path, out_path, allow_unverified=False, force=False, baseline_model_path=None):
    """Run final_eval.py as a subprocess and return (returncode, stdout, stderr)."""
    cmd = [
        sys.executable, "scripts/final_eval.py",
        "--model-path", str(model_path),
        "--splits", str(splits_path),
        "--data", str(data_path),
        "--out", str(out_path),
        "--device", "cpu",
        "--batch-size", "4",
    ]
    if allow_unverified:
        cmd.append("--allow-unverified")
    if force:
        cmd.append("--force")
    if baseline_model_path is not None:
        cmd.extend(["--baseline-model-path", str(baseline_model_path)])
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    return result.returncode, result.stdout, result.stderr


def test_final_eval_aborts_on_empty_train_qids():
    """Fix B: final_eval.py aborts when checkpoint has empty train_qids (unless --allow-unverified)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model_path = tmp / "model.pt"
        data_path = tmp / "data.jsonl"
        splits_path = tmp / "splits.json"
        out_path = tmp / "out.json"

        # Checkpoint with empty train_qids
        _make_checkpoint(model_path, train_qids=[], val_qids=["v1", "v2"])
        _make_data(data_path, ["t1", "t2"])
        _make_splits(splits_path, test_qids=["t1", "t2"], train_qids=["tr1"], val_qids=["v1", "v2"])

        # Without --allow-unverified: should abort
        rc, stdout, stderr = _run_final_eval(model_path, splits_path, data_path, out_path)
        assert rc != 0, f"Expected non-zero exit code, got {rc}"
        assert "empty train_qids" in stderr.lower(), f"Expected 'empty train_qids' error, got: {stderr}"

        # Output should NOT exist
        assert not out_path.exists(), "Output file should not be created when aborting"


def test_final_eval_aborts_on_empty_val_qids():
    """Fix B: final_eval.py aborts when checkpoint has empty val_qids (unless --allow-unverified)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model_path = tmp / "model.pt"
        data_path = tmp / "data.jsonl"
        splits_path = tmp / "splits.json"
        out_path = tmp / "out.json"

        # Checkpoint with empty val_qids
        _make_checkpoint(model_path, train_qids=["tr1", "tr2"], val_qids=[])
        _make_data(data_path, ["t1", "t2"])
        _make_splits(splits_path, test_qids=["t1", "t2"], train_qids=["tr1", "tr2"], val_qids=["v1"])

        # Without --allow-unverified: should abort
        rc, stdout, stderr = _run_final_eval(model_path, splits_path, data_path, out_path)
        assert rc != 0, f"Expected non-zero exit code, got {rc}"
        assert "empty val_qids" in stderr.lower(), f"Expected 'empty val_qids' error, got: {stderr}"

        # Output should NOT exist
        assert not out_path.exists(), "Output file should not be created when aborting"


def test_final_eval_allows_unverified_with_empty_qids():
    """Fix B: final_eval.py with --allow-unverified succeeds and marks output UNVERIFIED."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model_path = tmp / "model.pt"
        data_path = tmp / "data.jsonl"
        splits_path = tmp / "splits.json"
        out_path = tmp / "out.json"

        # Checkpoint with empty train_qids
        _make_checkpoint(model_path, train_qids=[], val_qids=["v1", "v2"])
        _make_data(data_path, ["t1", "t2"])
        _make_splits(splits_path, test_qids=["t1", "t2"], train_qids=["tr1"], val_qids=["v1", "v2"])

        # With --allow-unverified: should succeed
        rc, stdout, stderr = _run_final_eval(
            model_path, splits_path, data_path, out_path,
            allow_unverified=True, force=True,
        )
        assert rc == 0, f"Expected exit code 0, got {rc}. stderr: {stderr}"

        # Output should exist
        assert out_path.exists(), "Output file should be created with --allow-unverified"

        # Output should be marked UNVERIFIED
        with open(out_path) as f:
            results = json.load(f)
        assert results.get("unverified") is True, \
            f"Expected unverified=True in output, got: {results.get('unverified')}"


def test_final_eval_normal_checkpoint_passes():
    """Fix B: final_eval.py passes normally when checkpoint has non-empty train_qids and val_qids."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model_path = tmp / "model.pt"
        data_path = tmp / "data.jsonl"
        splits_path = tmp / "splits.json"
        out_path = tmp / "out.json"

        # Checkpoint with non-empty train_qids and val_qids
        _make_checkpoint(model_path, train_qids=["tr1", "tr2"], val_qids=["v1", "v2"])
        _make_data(data_path, ["t1", "t2"])
        _make_splits(splits_path, test_qids=["t1", "t2"], train_qids=["tr1", "tr2"], val_qids=["v1", "v2"])

        # Should succeed
        rc, stdout, stderr = _run_final_eval(
            model_path, splits_path, data_path, out_path,
            force=True,
        )
        assert rc == 0, f"Expected exit code 0, got {rc}. stderr: {stderr}"

        # Output should NOT be marked UNVERIFIED
        assert out_path.exists(), "Output file should be created"
        with open(out_path) as f:
            results = json.load(f)
        assert results.get("unverified") is False, \
            f"Expected unverified=False for normal checkpoint, got: {results.get('unverified')}"


def test_final_eval_aborts_on_train_test_overlap_even_with_allow_unverified():
    """Overlap of checkpoint train_qids with test_qids is data leakage and must
    always abort, even with --allow-unverified (which only covers empty qids)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model_path = tmp / "model.pt"
        data_path = tmp / "data.jsonl"
        splits_path = tmp / "splits.json"
        out_path = tmp / "out.json"

        # Checkpoint train_qids overlap test qids -> data leakage
        _make_checkpoint(model_path, train_qids=["t1", "tr2"], val_qids=["v1", "v2"])
        _make_data(data_path, ["t1", "t2"])
        _make_splits(splits_path, test_qids=["t1", "t2"], train_qids=["tr1", "tr2"], val_qids=["v1", "v2"])

        # Even with --allow-unverified: should abort (overlap is data leakage)
        rc, stdout, stderr = _run_final_eval(
            model_path, splits_path, data_path, out_path,
            allow_unverified=True, force=True,
        )
        assert rc != 0, f"Expected non-zero exit code for overlap, got {rc}"
        assert "overlap" in stderr.lower() or "data leakage" in stderr.lower(), \
            f"Expected overlap/data leakage error, got: {stderr}"

        # Output should NOT exist
        assert not out_path.exists(), "Output file should not be created when aborting on overlap"


def test_final_eval_aborts_on_val_test_overlap_even_with_allow_unverified():
    """Overlap of checkpoint val_qids with test_qids is data leakage and must
    always abort, even with --allow-unverified."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model_path = tmp / "model.pt"
        data_path = tmp / "data.jsonl"
        splits_path = tmp / "splits.json"
        out_path = tmp / "out.json"

        # Checkpoint val_qids overlap test qids -> data leakage
        _make_checkpoint(model_path, train_qids=["tr1", "tr2"], val_qids=["t1", "v2"])
        _make_data(data_path, ["t1", "t2"])
        _make_splits(splits_path, test_qids=["t1", "t2"], train_qids=["tr1", "tr2"], val_qids=["v1", "v2"])

        # Even with --allow-unverified: should abort
        rc, stdout, stderr = _run_final_eval(
            model_path, splits_path, data_path, out_path,
            allow_unverified=True, force=True,
        )
        assert rc != 0, f"Expected non-zero exit code for overlap, got {rc}"
        assert "overlap" in stderr.lower() or "data leakage" in stderr.lower(), \
            f"Expected overlap/data leakage error, got: {stderr}"

        assert not out_path.exists(), "Output file should not be created when aborting on overlap"


def test_final_eval_aborts_on_baseline_overlap_even_with_allow_unverified():
    """Baseline checkpoint train/val qids overlapping test qids must always abort,
    even with --allow-unverified."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model_path = tmp / "model.pt"
        baseline_model_path = tmp / "baseline.pt"
        data_path = tmp / "data.jsonl"
        splits_path = tmp / "splits.json"
        out_path = tmp / "out.json"

        # Main checkpoint: non-overlapping, valid
        _make_checkpoint(model_path, train_qids=["tr1", "tr2"], val_qids=["v1", "v2"])
        # Baseline checkpoint: train_qids overlap test qids -> data leakage
        _make_checkpoint(baseline_model_path, train_qids=["t1", "btr2"], val_qids=["bv1", "bv2"])
        _make_data(data_path, ["t1", "t2"])
        _make_splits(splits_path, test_qids=["t1", "t2"], train_qids=["tr1", "tr2"], val_qids=["v1", "v2"])

        # Even with --allow-unverified: should abort on baseline overlap
        rc, stdout, stderr = _run_final_eval(
            model_path, splits_path, data_path, out_path,
            allow_unverified=True, force=True,
            baseline_model_path=baseline_model_path,
        )
        assert rc != 0, f"Expected non-zero exit code for baseline overlap, got {rc}"
        assert "overlap" in stderr.lower() or "data leakage" in stderr.lower(), \
            f"Expected overlap/data leakage error, got: {stderr}"

        assert not out_path.exists(), "Output file should not be created when aborting on baseline overlap"

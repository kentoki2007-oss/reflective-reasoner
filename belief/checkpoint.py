"""
Checkpoint utilities for Reflective Reasoner.

Provides save_checkpoint and load_encoder functions for serializing and loading
ArgumentEncoder models with full configuration.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, TYPE_CHECKING

import torch

from belief.encoder import ArgumentEncoder
from belief.losses import TrainConfig

if TYPE_CHECKING:
    from belief.train import CommutativeEncoder


def save_checkpoint(
    encoder: ArgumentEncoder | CommutativeEncoder,
    optimizer: torch.optim.Optimizer | None,
    config: TrainConfig,
    epoch: int,
    val_metrics: dict[str, float] | None,
    path: str | Path,
    train_qids: list[str] | None = None,
    val_qids: list[str] | None = None,
) -> None:
    """
    Save a training checkpoint.

    Args:
        encoder: The ArgumentEncoder or CommutativeEncoder model.
        optimizer: The optimizer (optional, for resuming training).
        config: The TrainConfig used for training.
        epoch: The epoch number (0-indexed).
        val_metrics: Validation metrics dict (optional).
        path: Path to save the checkpoint.
        train_qids: List of training question IDs (for data leakage prevention).
        val_qids: List of validation question IDs (for data leakage prevention).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Determine encoder type
    encoder_type = type(encoder).__name__

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": encoder.state_dict(),
        "encoder_type": encoder_type,
        "encoder_config": {
            "embed_dim": encoder.embed_dim,
            "K_max": encoder.K_max,
            "hidden": encoder.hidden,
            "mode": getattr(encoder, "mode", "commutative"),
            "complex_dtype": str(getattr(encoder, "complex_dtype", torch.complex64)),
            "dropout": encoder.dropout,
            "strength_init": getattr(encoder, "strength_init", 0.05),
            "use_attention": getattr(encoder, "use_attention", False),
            "num_attention_heads": getattr(encoder, "num_attention_heads", 4),
        },
        "config": asdict(config),
        "val_metrics": val_metrics or {},
        "train_qids": train_qids or [],
        "val_qids": val_qids or [],
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    torch.save(checkpoint, path)


def load_encoder(
    path: str | Path,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> tuple[ArgumentEncoder | CommutativeEncoder, TrainConfig, dict[str, Any]]:
    """
    Load an encoder from a checkpoint.

    Args:
        path: Path to the checkpoint file.
        device: Device to load the model on.
        strict: Whether to enforce exact state dict match.

    Returns:
        Tuple of (encoder, config, checkpoint_dict).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    device = torch.device(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    # Reconstruct encoder from saved config
    enc_config = checkpoint.get("encoder_config", {})
    encoder_type = checkpoint.get("encoder_type", "ArgumentEncoder")

    if encoder_type == "CommutativeEncoder":
        from belief.train import CommutativeEncoder

        encoder = CommutativeEncoder(
            embed_dim=enc_config.get("embed_dim", 384),
            K_max=enc_config.get("K_max", 5),
            hidden=enc_config.get("hidden", 256),
            dropout=enc_config.get("dropout", 0.1),
        )
    else:
        encoder = ArgumentEncoder(
            embed_dim=enc_config.get("embed_dim", 384),
            K_max=enc_config.get("K_max", 5),
            hidden=enc_config.get("hidden", 256),
            mode=enc_config.get("mode", "soft_projector"),
            complex_dtype=getattr(torch, enc_config.get("complex_dtype", "complex64").split(".")[-1]),
            dropout=enc_config.get("dropout", 0.1),
            strength_init=enc_config.get("strength_init", 0.05),
            use_attention=enc_config.get("use_attention", False),
            num_attention_heads=enc_config.get("num_attention_heads", 4),
        )

    encoder.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    encoder.to(device)
    encoder.eval()

    # Reconstruct TrainConfig
    config_dict = checkpoint.get("config", {})
    config = TrainConfig(**config_dict)

    return encoder, config, checkpoint


def load_encoder_only(
    path: str | Path,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> ArgumentEncoder | CommutativeEncoder:
    """
    Load only the encoder from a checkpoint (convenience function).

    Args:
        path: Path to the checkpoint file.
        device: Device to load the model on.
        strict: Whether to enforce exact state dict match.

    Returns:
        The loaded encoder in eval mode.
    """
    encoder, _, _ = load_encoder(path, device, strict)
    return encoder


def is_trained_checkpoint(path: str | Path) -> bool:
    """
    Check if a checkpoint represents a trained model (epoch >= 0).

    Args:
        path: Path to the checkpoint file.

    Returns:
        True if the checkpoint has epoch >= 0 (i.e., was trained),
        False if epoch == -1 (initial random model).
    """
    try:
        path = Path(path)
        if not path.exists():
            return False
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        epoch = checkpoint.get("epoch", -1)
        return epoch >= 0
    except Exception:
        return False
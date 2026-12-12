"""
Training module for the Reflective Reasoner.

Implements the Dataset class, training loop with validation, early stopping,
baseline comparison, and checkpointing.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from belief.encoder import ArgumentEncoder, embed_texts
from belief.inputs import build_belief_inputs
from belief.losses import (
    TrainConfig,
    _born_probability_floor,
    neutral_loss,
    order_loss,
    strength_reg,
    validity_loss,
)
from belief.state import (
    apply_measurement,
    conflict,
    init_state,
    normalized_entropy,
    stance_probs,
    von_neumann_entropy,
)
from belief.checkpoint import save_checkpoint
from belief._tensor_utils import (
    coherence_l1,
    masked_kl_div,
    normalized_shannon_entropy,
    purity,
    shannon_entropy,
)


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------

class BeliefDataset(Dataset):
    """
    Dataset for Reflective Reasoner training.

    Loads JSONL data, embeds argument texts and stance texts once (cached),
    pads K to K_max with a mask, and returns batches of sequences.

    Split train/val BY QUESTION (never by sequence) to avoid leakage.
    Supports both random splits (by seed/val_ratio) and fixed splits (from splits.json).
    """

    def __init__(
        self,
        data_path: str | Path,
        encoder: ArgumentEncoder,
        K_max: int = 5,
        split: str = "train",
        val_ratio: float = 0.2,
        seed: int = 42,
        embed_cache_dir: str | Path | None = None,
        device: torch.device | str = "cpu",
        pair_mode: bool = False,
        init_coherence: float = 0.0,
        splits_path: str | Path | None = None,
    ):
        """
        Initialize the dataset.

        Args:
            data_path: Path to JSONL file.
            encoder: ArgumentEncoder instance (used for embed_dim and K_max).
            K_max: Maximum number of stances (3-5).
            split: "train", "val", or "test".
            val_ratio: Fraction of questions to use for validation (random split mode).
            seed: Random seed for splitting (random split mode).
            embed_cache_dir: Directory for embedding cache.
            device: Device for tensors.
            pair_mode: If True, returns order pairs instead of single sequences.
            init_coherence: Initial coherence for the density matrix (default 0.0).
                0.0 = fully mixed state, 1.0 = pure state.
            splits_path: Optional path to splits.json for fixed train/val/test splits.
                If provided, uses fixed splits instead of random split.
        """
        self.data_path = Path(data_path)
        self.encoder = encoder
        self.K_max = K_max
        self.split = split
        self.val_ratio = val_ratio
        self.seed = seed
        self.device = torch.device(device)
        self.pair_mode = pair_mode
        self.init_coherence = init_coherence
        self.splits_path = Path(splits_path) if splits_path else None

        # Load and split data by question
        self.questions = self._load_and_split()

        # Pre-compute embeddings for all argument texts and stance texts
        self._prepare_embeddings(embed_cache_dir)

        # Build sequence index and pair index
        if pair_mode:
            self.pair_items = self._build_pair_items()
        else:
            self.seq_items = self._build_seq_items()

    def _load_and_split(self) -> list[dict[str, Any]]:
        """Load JSONL and split by question ID."""
        with open(self.data_path, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f]

        # Group by question ID
        qid_to_data = {}
        for item in lines:
            qid = item["qid"]
            if qid not in qid_to_data:
                qid_to_data[qid] = item

        # If splits_path is provided, use fixed splits
        if self.splits_path is not None:
            return self._load_fixed_split(qid_to_data)

        # Otherwise, use random split (original behavior)
        qids = list(qid_to_data.keys())

        # Deterministic shuffle
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        perm = torch.randperm(len(qids), generator=generator)
        qids_shuffled = [qids[i] for i in perm]

        # Split
        n_val = int(len(qids_shuffled) * self.val_ratio)
        if self.split == "train":
            selected_qids = qids_shuffled[n_val:]
        elif self.split == "val":
            selected_qids = qids_shuffled[:n_val]
        else:
            raise ValueError(f"Unknown split: {self.split}. Must be 'train' or 'val' in random split mode.")

        return [qid_to_data[qid] for qid in selected_qids]

    def _load_fixed_split(self, qid_to_data: dict[str, dict]) -> list[dict[str, Any]]:
        """Load questions using fixed splits from splits.json."""
        with open(self.splits_path, "r", encoding="utf-8") as f:  # type: ignore[arg-type]
            splits = json.load(f)

        # Validate splits
        if self.split not in splits:
            raise ValueError(f"Split '{self.split}' not found in {self.splits_path}. Available: {list(splits.keys())}")

        # Check that train/val/test are pairwise disjoint (if all three exist)
        split_keys = [k for k in ["train", "val", "test"] if k in splits]
        for i, k1 in enumerate(split_keys):
            for k2 in split_keys[i+1:]:
                set1 = set(splits[k1])
                set2 = set(splits[k2])
                overlap = set1 & set2
                if overlap:
                    raise ValueError(f"Splits '{k1}' and '{k2}' have overlapping qids: {overlap}")

        # Check that every qid in the splits exists in the data
        all_split_qids = set()
        for k in split_keys:
            all_split_qids.update(splits[k])
        missing = all_split_qids - set(qid_to_data.keys())
        if missing:
            raise ValueError(f"The following qids in splits.json do not exist in the data: {missing}")

        selected_qids = splits[self.split]
        return [qid_to_data[qid] for qid in selected_qids]

    def _prepare_embeddings(self, cache_dir: str | Path | None):
        """Embed all unique argument texts and stance texts."""
        # Collect all unique texts
        arg_texts = []
        stance_texts = []

        for q in self.questions:
            # Arguments
            for arg in q["arguments"]:
                arg_texts.append(arg["text"])

            # Stances
            for stance in q["stances"]:
                stance_texts.append(stance)

        # Deduplicate while preserving order
        arg_texts = list(dict.fromkeys(arg_texts))
        stance_texts = list(dict.fromkeys(stance_texts))

        # Embed using cached embed_texts
        self.arg_embeddings = embed_texts(
            arg_texts,
            model_name="all-MiniLM-L6-v2",
            cache_dir=cache_dir,
            device=self.device,
        )  # (N_args, embed_dim)

        self.stance_embeddings = embed_texts(
            stance_texts,
            model_name="all-MiniLM-L6-v2",
            cache_dir=cache_dir,
            device=self.device,
        )  # (N_stances, embed_dim)

        # Create mappings
        self.arg_text_to_idx = {text: i for i, text in enumerate(arg_texts)}
        self.stance_text_to_idx = {text: i for i, text in enumerate(stance_texts)}

    def _build_seq_items(self) -> list[tuple[dict, dict]]:
        """Build list of (question, sequence) pairs for single-sequence mode."""
        items = []
        for q in self.questions:
            seqs = q.get("sequences", [])
            for seq_idx, seq in enumerate(seqs):
                items.append((q, seq))
        return items

    def _build_pair_items(self) -> list[tuple[dict, dict]]:
        """Build list of (question, order_pair) pairs for pair mode."""
        items = []
        for q in self.questions:
            pairs = q.get("order_pairs", [])
            for pair in pairs:
                items.append((q, pair))
        return items

    def __len__(self) -> int:
        """Return number of sequences (or pairs) across all questions."""
        if self.pair_mode:
            return len(self.pair_items)
        return len(self.seq_items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Get a single sequence or pair with all precomputed embeddings."""
        if self.pair_mode:
            q, pair = self.pair_items[idx]
            return self._process_pair(q, pair)
        else:
            q, seq = self.seq_items[idx]
            return self._process_sequence(q, seq)

    def _process_sequence(self, question: dict, sequence: dict) -> dict[str, Any]:
        """Process a single sequence into tensor format."""
        K = len(question["stances"])
        K_max = self.K_max

        # Use shared build_belief_inputs for train/inference parity
        rho_0, stance_embs, stance_mask = build_belief_inputs(
            question=question,
            encoder=self.encoder,
            K_max=K_max,
            init_coherence=self.init_coherence,
            device=self.device,
            embed_cache_dir=None,  # Embeddings are pre-computed and cached in dataset
        )

        # Prior probabilities (K,) -> pad to K_max
        prior = torch.tensor(question["prior"], dtype=torch.float32, device=self.device)
        if K < K_max:
            prior = F.pad(prior, (0, K_max - K), value=0.0)

        # Process arguments in order
        arg_order = sequence["order"]  # list of arg ids
        target_probs = sequence["target_probs"]  # list of list, length T
        T = len(arg_order)

        # Build argument embeddings and metadata for this sequence
        arg_embs: list[Tensor] = []
        arg_kinds: list[str] = []
        arg_target_stances: list[int | None] = []
        arg_strengths: list[float] = []

        for arg_id in arg_order:
            # Find argument in question
            arg_data = next(a for a in question["arguments"] if a["id"] == arg_id)
            arg_embs.append(self.arg_embeddings[self.arg_text_to_idx[arg_data["text"]]])
            arg_kinds.append(arg_data["kind"])
            arg_target_stances.append(arg_data["target_stance"])
            arg_strengths.append(arg_data["strength"])

        arg_embs_tensor = torch.stack(arg_embs).to(self.device)  # (T, embed_dim)
        arg_kinds = arg_kinds  # list of str
        arg_target_stances = arg_target_stances  # list of int or None
        arg_strengths_tensor = torch.tensor(arg_strengths, dtype=torch.float32, device=self.device)

        # Target probabilities (T, K) -> pad to (T, K_max)
        target_probs_tensor = torch.tensor(target_probs, dtype=torch.float32, device=self.device)
        if K < K_max:
            target_probs_tensor = F.pad(target_probs_tensor, (0, K_max - K), value=0.0)

        # Neutral mask (T,)
        neutral_mask = torch.tensor(
            [k == "neutral" for k in arg_kinds],
            dtype=torch.bool,
            device=self.device
        )

        return {
            "question_id": question["qid"],
            "sequence_idx": sequence.get("seq_idx", 0),
            "K": K,
            "K_max": K_max,
            "stance_embs": stance_embs,  # (K_max, embed_dim)
            "stance_mask": stance_mask,  # (K_max,)
            "prior": prior,  # (K_max,)
            "rho_0": rho_0,  # (K_max, K_max)
            "arg_embs": arg_embs_tensor,  # (T, embed_dim)
            "arg_kinds": arg_kinds,
            "arg_target_stances": arg_target_stances,
            "arg_strengths": arg_strengths_tensor,  # (T,)
            "target_probs": target_probs_tensor,  # (T, K_max)
            "target_final": target_probs_tensor[-1],  # (K_max,)
            "neutral_mask": neutral_mask,  # (T,)
            "final_target": torch.tensor(sequence["final_target"], dtype=torch.float32, device=self.device),
        }

    def _process_pair(self, question: dict, pair: dict) -> dict[str, Any]:
        """Process an order pair into tensor format for paired training."""
        K = len(question["stances"])
        K_max = self.K_max

        # Use shared build_belief_inputs for train/inference parity
        rho_0, stance_embs, stance_mask = build_belief_inputs(
            question=question,
            encoder=self.encoder,
            K_max=K_max,
            init_coherence=self.init_coherence,
            device=self.device,
            embed_cache_dir=None,
        )

        # Prior probabilities (K,) -> pad to K_max
        prior = torch.tensor(question["prior"], dtype=torch.float32, device=self.device)
        if K < K_max:
            prior = F.pad(prior, (0, K_max - K), value=0.0)

        # Get sequences A and B
        seq_a_idx = pair["seq_a"]
        seq_b_idx = pair["seq_b"]
        seq_a = question["sequences"][seq_a_idx]
        seq_b = question["sequences"][seq_b_idx]

        # Process both sequences
        def process_seq(seq):
            arg_order = seq["order"]
            target_probs = seq["target_probs"]
            T = len(arg_order)

            arg_embs = []
            arg_kinds = []
            arg_target_stances = []
            arg_strengths = []

            for arg_id in arg_order:
                arg_data = next(a for a in question["arguments"] if a["id"] == arg_id)
                arg_embs.append(self.arg_embeddings[self.arg_text_to_idx[arg_data["text"]]])
                arg_kinds.append(arg_data["kind"])
                arg_target_stances.append(arg_data["target_stance"])
                arg_strengths.append(arg_data["strength"])

            arg_embs = torch.stack(arg_embs).to(self.device)  # (T, embed_dim)
            arg_strengths = torch.tensor(arg_strengths, dtype=torch.float32, device=self.device)

            target_probs_tensor = torch.tensor(target_probs, dtype=torch.float32, device=self.device)
            if K < K_max:
                target_probs_tensor = F.pad(target_probs_tensor, (0, K_max - K), value=0.0)

            neutral_mask = torch.tensor(
                [k == "neutral" for k in arg_kinds],
                dtype=torch.bool,
                device=self.device
            )

            return {
                "arg_order": arg_order,
                "arg_embs": arg_embs,
                "arg_kinds": arg_kinds,
                "arg_target_stances": arg_target_stances,
                "arg_strengths": arg_strengths,
                "target_probs": target_probs_tensor,
                "neutral_mask": neutral_mask,
                "seq_len": T,
            }

        seq_a_data = process_seq(seq_a)
        seq_b_data = process_seq(seq_b)

        return {
            "question_id": question["qid"],
            "K": K,
            "K_max": K_max,
            "stance_embs": stance_embs,  # (K_max, embed_dim)
            "stance_mask": stance_mask,  # (K_max,)
            "prior": prior,  # (K_max,)
            "rho_0": rho_0,  # (K_max, K_max)
            "seq_a": seq_a_data,
            "seq_b": seq_b_data,
            "should_differ": pair["should_differ"],
            "min_tv_gap": pair["min_tv_gap"],
        }


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Collate function for DataLoader.

    Pads sequences to the same T within the batch.
    """
    # Check if batch is in pair mode
    is_pair = "seq_a" in batch[0]

    if is_pair:
        return collate_pair_fn(batch)

    # Original single-sequence collate
    # Find max T in batch
    max_T = max(len(item["arg_embs"]) for item in batch)

    # Stack fixed-size tensors
    K_max = batch[0]["K_max"]
    embed_dim = batch[0]["stance_embs"].shape[-1]
    B = len(batch)

    # Stance embeddings: (B, K_max, embed_dim)
    stance_embs = torch.stack([item["stance_embs"] for item in batch])
    stance_mask = torch.stack([item["stance_mask"] for item in batch])
    prior = torch.stack([item["prior"] for item in batch])
    rho_0 = torch.stack([item["rho_0"] for item in batch])

    # Variable length: arguments
    arg_embs = torch.zeros(B, max_T, embed_dim, dtype=torch.float32, device=batch[0]["arg_embs"].device)
    target_probs = torch.zeros(B, max_T, K_max, dtype=torch.float32, device=batch[0]["target_probs"].device)
    arg_strengths = torch.zeros(B, max_T, dtype=torch.float32, device=batch[0]["arg_strengths"].device)
    neutral_mask = torch.zeros(B, max_T, dtype=torch.bool, device=batch[0]["neutral_mask"].device)
    arg_kinds = []
    arg_target_stances = []
    seq_lens = []

    for i, item in enumerate(batch):
        T = len(item["arg_embs"])
        seq_lens.append(T)
        arg_embs[i, :T] = item["arg_embs"]
        target_probs[i, :T] = item["target_probs"]
        arg_strengths[i, :T] = item["arg_strengths"]
        neutral_mask[i, :T] = item["neutral_mask"]
        arg_kinds.append(item["arg_kinds"])
        arg_target_stances.append(item["arg_target_stances"])

    return {
        "question_ids": [item["question_id"] for item in batch],
        "sequence_indices": [item["sequence_idx"] for item in batch],
        "K": torch.tensor([item["K"] for item in batch]),
        "K_max": K_max,
        "stance_embs": stance_embs,
        "stance_mask": stance_mask,
        "prior": prior,
        "rho_0": rho_0,
        "arg_embs": arg_embs,
        "arg_kinds": arg_kinds,
        "arg_target_stances": arg_target_stances,
        "arg_strengths": arg_strengths,
        "target_probs": target_probs,
        "target_final": torch.stack([item["target_final"] for item in batch]),
        "neutral_mask": neutral_mask,
        # Use target_final (already padded to K_max) instead of final_target
        "final_targets": torch.stack([item["target_final"] for item in batch]),
        "seq_lens": torch.tensor(seq_lens),
    }


def collate_pair_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate function for order pair batches."""
    # Find max T across both sequences in all pairs
    max_T_a = max(len(item["seq_a"]["arg_embs"]) for item in batch)
    max_T_b = max(len(item["seq_b"]["arg_embs"]) for item in batch)
    max_T = max(max_T_a, max_T_b)

    K_max = batch[0]["K_max"]
    embed_dim = batch[0]["stance_embs"].shape[-1]
    B = len(batch)

    # Stack fixed-size tensors
    stance_embs = torch.stack([item["stance_embs"] for item in batch])
    stance_mask = torch.stack([item["stance_mask"] for item in batch])
    prior = torch.stack([item["prior"] for item in batch])
    rho_0 = torch.stack([item["rho_0"] for item in batch])

    # Sequence A data
    arg_embs_a = torch.zeros(B, max_T, embed_dim, dtype=torch.float32, device=batch[0]["seq_a"]["arg_embs"].device)
    target_probs_a = torch.zeros(B, max_T, K_max, dtype=torch.float32, device=batch[0]["seq_a"]["target_probs"].device)
    arg_strengths_a = torch.zeros(B, max_T, dtype=torch.float32, device=batch[0]["seq_a"]["arg_strengths"].device)
    neutral_mask_a = torch.zeros(B, max_T, dtype=torch.bool, device=batch[0]["seq_a"]["neutral_mask"].device)
    seq_lens_a = []

    # Sequence B data
    arg_embs_b = torch.zeros(B, max_T, embed_dim, dtype=torch.float32, device=batch[0]["seq_b"]["arg_embs"].device)
    target_probs_b = torch.zeros(B, max_T, K_max, dtype=torch.float32, device=batch[0]["seq_b"]["target_probs"].device)
    arg_strengths_b = torch.zeros(B, max_T, dtype=torch.float32, device=batch[0]["seq_b"]["arg_strengths"].device)
    neutral_mask_b = torch.zeros(B, max_T, dtype=torch.bool, device=batch[0]["seq_b"]["neutral_mask"].device)
    seq_lens_b = []

    should_differ = []
    min_tv_gaps = []

    for i, item in enumerate(batch):
        # Sequence A
        T_a = item["seq_a"]["seq_len"]
        seq_lens_a.append(T_a)
        arg_embs_a[i, :T_a] = item["seq_a"]["arg_embs"]
        target_probs_a[i, :T_a] = item["seq_a"]["target_probs"]
        arg_strengths_a[i, :T_a] = item["seq_a"]["arg_strengths"]
        neutral_mask_a[i, :T_a] = item["seq_a"]["neutral_mask"]

        # Sequence B
        T_b = item["seq_b"]["seq_len"]
        seq_lens_b.append(T_b)
        arg_embs_b[i, :T_b] = item["seq_b"]["arg_embs"]
        target_probs_b[i, :T_b] = item["seq_b"]["target_probs"]
        arg_strengths_b[i, :T_b] = item["seq_b"]["arg_strengths"]
        neutral_mask_b[i, :T_b] = item["seq_b"]["neutral_mask"]

        should_differ.append(item["should_differ"])
        min_tv_gaps.append(item["min_tv_gap"])

    return {
        "question_ids": [item["question_id"] for item in batch],
        "K": torch.tensor([item["K"] for item in batch]),
        "K_max": K_max,
        "stance_embs": stance_embs,
        "stance_mask": stance_mask,
        "prior": prior,
        "rho_0": rho_0,
        # Sequence A
        "arg_embs_a": arg_embs_a,
        "target_probs_a": target_probs_a,
        "arg_strengths_a": arg_strengths_a,
        "neutral_mask_a": neutral_mask_a,
        "seq_lens_a": torch.tensor(seq_lens_a),
        # Sequence B
        "arg_embs_b": arg_embs_b,
        "target_probs_b": target_probs_b,
        "arg_strengths_b": arg_strengths_b,
        "neutral_mask_b": neutral_mask_b,
        "seq_lens_b": torch.tensor(seq_lens_b),
        # Pair metadata
        "should_differ": torch.tensor(should_differ, dtype=torch.bool),
        "min_tv_gap": torch.tensor(min_tv_gaps, dtype=torch.float32),
    }


# -----------------------------------------------------------------------------
# Training utilities
# -----------------------------------------------------------------------------

from belief._tensor_utils import masked_kl_div

# Note: _masked_kl_div and _ensure_batch_t are now in belief._tensor_utils
# This file uses masked_kl_div from _tensor_utils for the main KL computation.


def unroll_sequence(
    encoder: ArgumentEncoder,
    batch: dict[str, Any],
    config: TrainConfig,
) -> dict[str, Any]:
    """
    Unroll a batch of sequences step by step.

    Args:
        encoder: ArgumentEncoder module.
        batch: Batch from collate_fn (single sequence mode).
        config: TrainConfig.

    Returns:
        Dict with:
            - rho_sequence: (B, T, K_max, K_max) density matrices
            - strengths: (B, T) strength values
            - born_probs: (B, T) Born probabilities
            - final_probs: (B, K_max) final stance probabilities
            - final_rho: (B, K_max, K_max) final density matrix
    """
    B = batch["arg_embs"].shape[0]
    T_max = batch["arg_embs"].shape[1]
    K_max = batch["K_max"]
    device = batch["arg_embs"].device

    # Initial state: (B, K_max, K_max) - clone to avoid modifying batch tensor
    rho = batch["rho_0"].clone()

    # Storage
    rho_sequence = torch.zeros(B, T_max, K_max, K_max, dtype=torch.complex64, device=device)
    strengths = torch.zeros(B, T_max, dtype=torch.float32, device=device)
    born_probs = torch.zeros(B, T_max, dtype=torch.float32, device=device)

    stance_embs = batch["stance_embs"]  # (B, K_max, embed_dim)
    stance_mask = batch["stance_mask"]  # (B, K_max)
    seq_lens = batch["seq_lens"]  # (B,)

    # Process each step
    for t in range(T_max):
        # Only process up to actual sequence length
        active = t < seq_lens

        if not active.any():
            break

        # Get embeddings for this step
        arg_emb_t = batch["arg_embs"][active, t]  # (B_active, embed_dim)

        # Compute measurement operator M
        # We need stance_embs for active batch items
        stance_embs_active = stance_embs[active]
        stance_mask_active = stance_mask[active]

        # Forward pass through encoder
        M, diag = encoder(arg_emb_t, stance_embs_active, stance_mask_active)

        # Rebuild M with capped strength using helper
        M, s_capped = _build_M(encoder, M, diag, stance_mask_active, config, K_max, device)

        # Apply measurement
        rho_active = rho[active]
        rho_new, born = apply_measurement(rho_active, M)

        # Store
        rho_sequence[active, t] = rho_new
        strengths[active, t] = s_capped
        born_probs[active, t] = born

        # Update rho for next step
        rho[active] = rho_new

    # Final stance probabilities
    final_probs = stance_probs(rho)  # (B, K_max)

    return {
        "rho_sequence": rho_sequence,
        "strengths": strengths,
        "born_probs": born_probs,
        "final_probs": final_probs,
        "final_rho": rho,  # Final density matrix
    }


def _build_M(
    encoder: ArgumentEncoder,
    M_enc: Tensor,
    diag: dict[str, Tensor],
    stance_mask_active: Tensor,
    config: TrainConfig,
    K_max: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """
    Build measurement operator M from encoder diagnostics.
    For soft_projector: rebuilds M with capped strength.
    For full_psd / commutative: uses encoder's M as-is.

    Returns:
        Tuple of (M, s_capped) where s_capped is the capped strength for logging.
    """
    if encoder.mode == "soft_projector":
        s = diag["strength"]
        s_capped = config.strength_cap * s
        v = diag["direction"]
        I = torch.eye(K_max, dtype=torch.complex64, device=device).unsqueeze(0).expand(s_capped.shape[0], -1, -1)
        s_b = s_capped.unsqueeze(-1).unsqueeze(-1)
        v_outer = torch.einsum("bi,bj->bij", v, v.conj())
        M = (1 - s_b) * I + s_b * v_outer

        mask_active_row = stance_mask_active.unsqueeze(-1).to(M.dtype)
        mask_active_col = stance_mask_active.unsqueeze(-2).to(M.dtype)
        M = M * mask_active_row * mask_active_col
        eps = 1e-4
        mask_inactive = (~stance_mask_active).to(M.dtype)
        M = M + eps * torch.diag_embed(mask_inactive)
        return M, s_capped
    else:
        # For full_psd and commutative modes, use the encoder's M and strength as-is
        return M_enc, diag["strength"]


def unroll_sequence_pair(
    encoder: ArgumentEncoder,
    batch: dict[str, Any],
    config: TrainConfig,
) -> dict[str, Any]:
    """
    Unroll a batch of order pairs step by step.

    For each pair, compute M ONCE per unique argument id, then apply
    those same M tensors in order A and order B. Never call the encoder
    twice for the same argument.

    Args:
        encoder: ArgumentEncoder module.
        batch: Batch from collate_pair_fn.
        config: TrainConfig.

    Returns:
        Dict with:
            - final_probs_a: (B, K_max) final probs for sequence A
            - final_probs_b: (B, K_max) final probs for sequence B
            - final_rho_a: (B, K_max, K_max) final rho for sequence A
            - final_rho_b: (B, K_max, K_max) final rho for sequence B
    """
    B = batch["arg_embs_a"].shape[0]
    K_max = batch["K_max"]
    device = batch["arg_embs_a"].device

    stance_embs = batch["stance_embs"]  # (B, K_max, embed_dim)
    stance_mask = batch["stance_mask"]  # (B, K_max)
    rho_0 = batch["rho_0"]  # (B, K_max, K_max)

    seq_lens_a = batch["seq_lens_a"]
    seq_lens_b = batch["seq_lens_b"]
    T_max = batch["arg_embs_a"].shape[1]

    # To avoid dropout noise: run encoder in eval mode so same argument gets same M in both sequences.
    # Gradients still flow through the measurement operators.
    was_training = encoder.training
    encoder.eval()
    try:
        # Unroll sequence A
        rho_a = rho_0.clone()
        for t in range(T_max):
            active = t < seq_lens_a
            if not active.any():
                break
            arg_emb_t = batch["arg_embs_a"][active, t]
            stance_embs_active = stance_embs[active]
            stance_mask_active = stance_mask[active]

            M, diag = encoder(arg_emb_t, stance_embs_active, stance_mask_active)
            M, _ = _build_M(encoder, M, diag, stance_mask_active, config, K_max, device)

            rho_active = rho_a[active]
            rho_new, _ = apply_measurement(rho_active, M)
            rho_a[active] = rho_new

        final_probs_a = stance_probs(rho_a)

        # Unroll sequence B
        rho_b = rho_0.clone()
        for t in range(T_max):
            active = t < seq_lens_b
            if not active.any():
                break
            arg_emb_t = batch["arg_embs_b"][active, t]
            stance_embs_active = stance_embs[active]
            stance_mask_active = stance_mask[active]

            M, diag = encoder(arg_emb_t, stance_embs_active, stance_mask_active)
            M, _ = _build_M(encoder, M, diag, stance_mask_active, config, K_max, device)

            rho_active = rho_b[active]
            rho_new, _ = apply_measurement(rho_active, M)
            rho_b[active] = rho_new

        final_probs_b = stance_probs(rho_b)
    finally:
        encoder.train(was_training)

    return {
        "final_probs_a": final_probs_a,
        "final_probs_b": final_probs_b,
        "final_rho_a": rho_a,
        "final_rho_b": rho_b,
    }


def compute_losses(
    encoder: ArgumentEncoder,
    batch: dict[str, Any],
    unrolled: dict[str, Any],
    config: TrainConfig,
    epoch: int = 0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    Compute all loss components for a batch.

    Returns:
        total_loss, parts_dict
    """
    B = batch["arg_embs"].shape[0]
    T_max = batch["arg_embs"].shape[1]
    K_max = batch["K_max"]
    device = batch["arg_embs"].device

    # Stance mask for valid positions (B, K_max)
    stance_mask = batch["stance_mask"]

    # --- Step loss ---
    # target_probs: (B, T_max, K_max)
    # rho_sequence: (B, T_max, K_max, K_max)
    # Mask out padded steps
    seq_lens = batch["seq_lens"]
    step_mask = torch.zeros(B, T_max, dtype=torch.bool, device=device)
    for b in range(B):
        step_mask[b, :seq_lens[b]] = True

    # Compute step loss only on valid steps
    rho_seq_valid = unrolled["rho_sequence"][step_mask]  # (N_valid, K_max, K_max)
    target_valid = batch["target_probs"][step_mask]  # (N_valid, K_max)

    total_loss = torch.tensor(0.0, device=device)
    all_parts = {}

    # Step loss - use masked KL div over valid stances with prob_floor
    if config.step_loss_weight > 0:
        probs_flat = stance_probs(rho_seq_valid)  # (N_valid, K_max)

        # Build per-step stance mask: (N_valid, K_max)
        # Expand stance_mask (B, K_max) to (B, T_max, K_max) then select valid steps
        stance_mask_expanded = stance_mask.unsqueeze(1).expand(B, T_max, K_max)  # (B, T_max, K_max)
        stance_mask_valid = stance_mask_expanded[step_mask]  # (N_valid, K_max)

        # Use masked_kl_div with prob_floor from config
        loss_step = masked_kl_div(target_valid, probs_flat, stance_mask_valid, eps=0.02, prob_floor=config.prob_floor)
        all_parts["step_loss"] = loss_step.detach()
        total_loss = total_loss + config.step_loss_weight * loss_step

    # Final loss - use masked KL div over valid stances with prob_floor
    if config.final_loss_weight > 0:
        final_probs = unrolled["final_probs"]  # (B, K_max)
        final_targets = batch["final_targets"]  # (B, K_max)

        final_losses = []
        for b in range(B):
            loss_f = masked_kl_div(final_targets[b], final_probs[b], stance_mask[b], eps=0.02, prob_floor=config.prob_floor)
            final_losses.append(loss_f)
        loss_final = torch.stack(final_losses).mean()
        all_parts["final_loss"] = loss_final.detach()
        total_loss = total_loss + config.final_loss_weight * loss_final

    # Neutral loss
    if config.neutral_loss_weight > 0:
        neutral_mask = batch["neutral_mask"]  # (B, T_max)
        rho_seq = unrolled["rho_sequence"]  # (B, T_max, K, K)
        stance_mask = batch["stance_mask"]  # (B, K_max)

        neutral_losses = []
        for b in range(B):
            seq_len = seq_lens[b].item()
            for t in range(seq_len):
                if neutral_mask[b, t]:
                    rho_before = rho_seq[b, t-1] if t > 0 else batch["rho_0"][b]
                    rho_after = rho_seq[b, t]
                    loss_n, parts = neutral_loss(rho_before, rho_after, torch.tensor(True, device=device), stance_mask[b])
                    neutral_losses.append(loss_n)

        if neutral_losses:
            loss_neutral = torch.stack(neutral_losses).mean()
            all_parts["neutral_loss"] = loss_neutral.detach()
            total_loss = total_loss + config.neutral_loss_weight * loss_neutral
        else:
            all_parts["neutral_loss"] = torch.tensor(0.0, device=device)

    # Strength regularization - only on valid (non-padded) steps
    if config.strength_reg_weight > 0:
        strengths_valid = unrolled["strengths"][step_mask]
        loss_strength, parts = strength_reg(strengths_valid)
        all_parts.update({f"strength_{k}": v for k, v in parts.items()})
        total_loss = total_loss + config.strength_reg_weight * loss_strength

    # Additional L1 strength regularization (Phase 2)
    if config.strength_l1_weight > 0:
        strengths_valid = unrolled["strengths"][step_mask]
        l1_loss = strengths_valid.abs().mean()
        all_parts["strength_l1_extra"] = l1_loss.detach()
        total_loss = total_loss + config.strength_l1_weight * l1_loss

    # Strength floor penalty (Phase 2) - soft penalty keeping mean strength above floor for first N epochs
    if config.strength_floor_epochs > 0 and epoch < config.strength_floor_epochs:
        strengths_valid = unrolled["strengths"][step_mask]
        mean_strength = strengths_valid.mean()
        # Soft penalty: relu(floor - mean_strength)
        floor_penalty = torch.relu(config.strength_floor_value - mean_strength)
        all_parts["strength_floor_penalty"] = floor_penalty.detach()
        total_loss = total_loss + floor_penalty

    # Born probability floor penalty
    if config.born_floor_weight > 0:
        born_valid = unrolled["born_probs"][step_mask]
        loss_born = _born_probability_floor(born_valid, config.born_floor).mean()
        all_parts["born_floor_penalty"] = loss_born.detach()
        total_loss = total_loss + config.born_floor_weight * loss_born

    # Validity loss (monitoring) - on final density matrix
    if config.validity_loss_weight > 0:
        loss_valid, parts = validity_loss(unrolled["final_rho"])
        all_parts.update({f"validity_{k}": v for k, v in parts.items()})
        total_loss = total_loss + config.validity_loss_weight * loss_valid

    all_parts["total_loss"] = total_loss.detach()

    return total_loss, all_parts


def compute_losses_pair(
    encoder: ArgumentEncoder,
    batch: dict[str, Any],
    unrolled_pair: dict[str, Any],
    config: TrainConfig,
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    Compute loss for order pairs (order loss).
    """
    device = batch["arg_embs_a"].device
    total_loss = torch.tensor(0.0, device=device)
    all_parts = {}

    # Order loss
    if config.order_loss_weight > 0:
        final_probs_a = unrolled_pair["final_probs_a"]
        final_probs_b = unrolled_pair["final_probs_b"]
        should_differ = batch["should_differ"]
        min_tv_gap = batch["min_tv_gap"]  # Per-pair tensor

        loss_order, parts = order_loss(final_probs_a, final_probs_b, should_differ, min_tv_gap)
        all_parts["order_loss"] = parts["order_loss"]
        total_loss = total_loss + config.order_loss_weight * loss_order

        # Log order TV for should_differ=True and False separately
        tv = parts["order_tv"]
        diff_mask = should_differ
        same_mask = ~should_differ
        if diff_mask.any():
            all_parts["order_tv_should_differ"] = tv[diff_mask].mean().detach()
        if same_mask.any():
            all_parts["order_tv_should_not_differ"] = tv[same_mask].mean().detach()

    all_parts["total_loss"] = total_loss.detach()

    return total_loss, all_parts


# -----------------------------------------------------------------------------
# Validation metrics
# -----------------------------------------------------------------------------

def _masked_kl_eval(p: Tensor, q: Tensor, mask: Tensor, prob_floor: float = 0.0) -> tuple[float, float]:
    """
    Compute KL(p || q) with label smoothing over valid (masked) positions.
    Returns a tuple of (floored_kl, raw_kl) as Python floats.
    """
    # Floored KL
    floored_kl = masked_kl_div(p, q, mask, eps=0.02, prob_floor=prob_floor).item()
    # Raw KL (no prob_floor)
    raw_kl = masked_kl_div(p, q, mask, eps=0.02, prob_floor=0.0).item()
    return floored_kl, raw_kl


@torch.no_grad()
def evaluate(
    encoder: ArgumentEncoder,
    dataloader: DataLoader,
    config: TrainConfig,
    pair_loader: DataLoader | None = None,
) -> dict[str, float]:
    """
    Evaluate model on validation set.

    Args:
        encoder: ArgumentEncoder in eval mode.
        dataloader: Validation DataLoader (single sequences).
        config: TrainConfig.
        pair_loader: Optional validation DataLoader for order pairs.

    Returns:
        Dict of metrics.
    """
    encoder.eval()
    device = next(encoder.parameters()).device

    all_kl_floored = []
    all_kl_raw = []
    all_final_kl_floored = []
    all_final_kl_raw = []
    all_argmax_acc = []
    all_neutral_tv = []
    all_mean_vn_entropy = []
    all_mean_shannon_entropy = []
    all_mean_norm_shannon_entropy = []
    all_mean_purity = []
    all_mean_coherence_l1 = []
    all_mean_strength = []
    all_mean_born = []

    for batch in dataloader:
        # Move to device
        for key, val in batch.items():
            if isinstance(val, torch.Tensor):
                batch[key] = val.to(device)

        unrolled = unroll_sequence(encoder, batch, config)

        # Step KL - only over valid steps and valid stances
        seq_lens = batch["seq_lens"]
        step_mask = torch.zeros_like(batch["neutral_mask"])
        for b in range(len(seq_lens)):
            step_mask[b, :seq_lens[b]] = True

        rho_seq_valid = unrolled["rho_sequence"][step_mask]
        target_valid = batch["target_probs"][step_mask]
        probs_valid = stance_probs(rho_seq_valid)

        # Build per-step stance mask
        T_max = batch["arg_embs"].shape[1]
        stance_mask = batch["stance_mask"]  # (B, K_max)
        stance_mask_expanded = stance_mask.unsqueeze(1).expand(-1, T_max, -1)  # (B, T_max, K_max)
        stance_mask_valid = stance_mask_expanded[step_mask]  # (N_valid, K_max)

        # Compute KL per step over valid stances (both floored and raw)
        for i in range(rho_seq_valid.shape[0]):
            kl_floored, kl_raw = _masked_kl_eval(target_valid[i], probs_valid[i], stance_mask_valid[i], config.prob_floor)
            all_kl_floored.append(kl_floored)
            all_kl_raw.append(kl_raw)

        # Final KL - over valid stances per batch item (both floored and raw)
        final_probs = unrolled["final_probs"]
        final_targets = batch["final_targets"]
        for b in range(len(seq_lens)):
            kl_floored, kl_raw = _masked_kl_eval(final_targets[b], final_probs[b], batch["stance_mask"][b], config.prob_floor)
            all_final_kl_floored.append(kl_floored)
            all_final_kl_raw.append(kl_raw)

        # Argmax accuracy - only over valid stances
        for b in range(len(seq_lens)):
            # Only consider valid stances for argmax
            mask = batch["stance_mask"][b]
            pred_probs = final_probs[b].clone()
            pred_probs[~mask] = -1  # Mask out invalid
            pred_stance = pred_probs.argmax(-1).item()
            true_probs = final_targets[b].clone()
            true_probs[~mask] = -1
            true_stance = true_probs.argmax(-1).item()
            acc = 1.0 if pred_stance == true_stance else 0.0
            all_argmax_acc.append(acc)

        # Neutral TV
        neutral_mask = batch["neutral_mask"]
        rho_seq = unrolled["rho_sequence"]
        for b in range(len(seq_lens)):
            seq_len = seq_lens[b].item()
            for t in range(seq_len):
                if neutral_mask[b, t]:
                    rho_before = rho_seq[b, t-1] if t > 0 else batch["rho_0"][b]
                    rho_after = rho_seq[b, t]
                    tv = 0.5 * (stance_probs(rho_before) - stance_probs(rho_after)).abs().sum().item()
                    all_neutral_tv.append(tv)

        # Entropy metrics - use final density matrix
        vn_entropy = von_neumann_entropy(unrolled["final_rho"]).mean().item()
        all_mean_vn_entropy.append(vn_entropy)

        # Shannon entropy and normalized Shannon entropy of stance probabilities
        final_probs_all = stance_probs(unrolled["final_rho"])
        for b in range(len(seq_lens)):
            mask = batch["stance_mask"][b]
            sh_ent = shannon_entropy(final_probs_all[b], mask).item()
            norm_sh_ent = normalized_shannon_entropy(final_probs_all[b], mask).item()
            pur = purity(unrolled["final_rho"][b]).item()
            coh = coherence_l1(unrolled["final_rho"][b]).item()
            all_mean_shannon_entropy.append(sh_ent)
            all_mean_norm_shannon_entropy.append(norm_sh_ent)
            all_mean_purity.append(pur)
            all_mean_coherence_l1.append(coh)

        # Strength and Born prob stats - only over valid steps
        strengths_valid = unrolled["strengths"][step_mask]
        born_valid = unrolled["born_probs"][step_mask]
        all_mean_strength.append(strengths_valid.mean().item())
        all_mean_born.append(born_valid.mean().item())

    metrics = {
        "val_mean_kl_floored": float(torch.tensor(all_kl_floored).mean()) if all_kl_floored else 0.0,
        "val_mean_kl_raw": float(torch.tensor(all_kl_raw).mean()) if all_kl_raw else 0.0,
        "val_final_kl_floored": float(torch.tensor(all_final_kl_floored).mean()) if all_final_kl_floored else 0.0,
        "val_final_kl_raw": float(torch.tensor(all_final_kl_raw).mean()) if all_final_kl_raw else 0.0,
        "val_argmax_acc": float(torch.tensor(all_argmax_acc).mean()) if all_argmax_acc else 0.0,
        "val_neutral_tv": float(torch.tensor(all_neutral_tv).mean()) if all_neutral_tv else 0.0,
        "val_mean_vn_entropy": float(torch.tensor(all_mean_vn_entropy).mean()) if all_mean_vn_entropy else 0.0,
        "val_mean_shannon_entropy": float(torch.tensor(all_mean_shannon_entropy).mean()) if all_mean_shannon_entropy else 0.0,
        "val_mean_norm_shannon_entropy": float(torch.tensor(all_mean_norm_shannon_entropy).mean()) if all_mean_norm_shannon_entropy else 0.0,
        "val_mean_purity": float(torch.tensor(all_mean_purity).mean()) if all_mean_purity else 0.0,
        "val_mean_coherence_l1": float(torch.tensor(all_mean_coherence_l1).mean()) if all_mean_coherence_l1 else 0.0,
        "val_mean_strength": float(torch.tensor(all_mean_strength).mean()) if all_mean_strength else 0.0,
        "val_mean_born": float(torch.tensor(all_mean_born).mean()) if all_mean_born else 0.0,
    }

    # Order-effect gap if pair_loader provided
    if pair_loader is not None:
        metrics["val_order_gap"], metrics["val_order_leak"] = evaluate_order_pairs(encoder, pair_loader, config, device)

    return metrics


@torch.no_grad()
def evaluate_order_pairs(
    encoder: ArgumentEncoder,
    pair_loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
) -> tuple[float, float]:
    """
    Evaluate order pairs for order-effect metrics using a pair-mode DataLoader.

    Returns:
        (val_order_gap, val_order_leak)
        - val_order_gap: mean TV for should_differ=True pairs
        - val_order_leak: mean TV for should_differ=False pairs
    """
    encoder.eval()
    should_differ_tvs = []
    should_not_differ_tvs = []

    for batch in pair_loader:
        # Move to device
        for key, val in batch.items():
            if isinstance(val, torch.Tensor):
                batch[key] = val.to(device)

        # Unroll pair
        unrolled_pair = unroll_sequence_pair(encoder, batch, config)

        final_probs_a = unrolled_pair["final_probs_a"]
        final_probs_b = unrolled_pair["final_probs_b"]
        should_differ = batch["should_differ"]

        # Compute TV distance for each pair
        tv = 0.5 * (final_probs_a - final_probs_b).abs().sum(dim=-1)  # (B,)

        # Separate should_differ and should_not_differ
        diff_mask = should_differ
        same_mask = ~should_differ

        if diff_mask.any():
            should_differ_tvs.extend(tv[diff_mask].cpu().tolist())
        if same_mask.any():
            should_not_differ_tvs.extend(tv[same_mask].cpu().tolist())

    val_order_gap = float(torch.tensor(should_differ_tvs).mean()) if should_differ_tvs else 0.0
    val_order_leak = float(torch.tensor(should_not_differ_tvs).mean()) if should_not_differ_tvs else 0.0

    return val_order_gap, val_order_leak


# -----------------------------------------------------------------------------
# Commutative baseline
# -----------------------------------------------------------------------------

class CommutativeEncoder(nn.Module):
    """
    Baseline encoder that produces diagonal M (no phases, no interference).

    M = diag(m_1, ..., m_K) with m_k in (0, 1].
    This is equivalent to classical Bayesian updating with no order effects.
    """

    def __init__(self, embed_dim: int, K_max: int = 5, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.K_max = K_max
        self.hidden = hidden
        self.dropout = dropout
        self.mode = "commutative"

        self.mlp = nn.Sequential(
            nn.Linear(3 * embed_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, arg_emb: Tensor, stance_embs: Tensor, stance_mask: Tensor | None = None):
        """Return diagonal M and diagnostics."""
        was_unbatched = arg_emb.dim() == 1
        if was_unbatched:
            arg_emb = arg_emb.unsqueeze(0)
            stance_embs = stance_embs.unsqueeze(0)
            if stance_mask is not None:
                stance_mask = stance_mask.unsqueeze(0)

        B, K, _ = stance_embs.shape
        device = arg_emb.device

        # Build features
        arg_expanded = arg_emb.unsqueeze(1).expand(B, K, -1)
        product = arg_expanded * stance_embs
        features = torch.cat([arg_expanded, stance_embs, product], dim=-1)  # (B, K, 3*embed_dim)

        # Diagonal elements
        m_diag = self.mlp(features).squeeze(-1)  # (B, K), in (0, 1)

        if stance_mask is not None:
            m_diag = m_diag.masked_fill(~stance_mask, 1.0)  # Masked = identity

        # Build diagonal M
        M = torch.diag_embed(m_diag.to(dtype=torch.complex64))  # (B, K, K)

        if was_unbatched:
            M = M.squeeze(0)
            m_diag = m_diag.squeeze(0)

        return M, {"strength": 1.0 - m_diag.mean(-1), "diagonal": m_diag}


# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------

def train(
    encoder: ArgumentEncoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    val_pair_loader: DataLoader | None = None,
    train_pair_loader: DataLoader | None = None,
    train_qids: list[str] | None = None,
    val_qids: list[str] | None = None,
    data_path: str | Path | None = None,
    splits_path: str | Path | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """
    Main training loop.

    Args:
        encoder: ArgumentEncoder model.
        train_loader: Training DataLoader (single sequences).
        val_loader: Validation DataLoader (single sequences).
        config: TrainConfig.
        val_pair_loader: Optional validation DataLoader for order pairs.
        train_pair_loader: Optional training DataLoader for order pairs.
        train_qids: List of training question IDs (for checkpoint metadata).
        val_qids: List of validation question IDs (for checkpoint metadata).
        data_path: Path to data JSONL (for checkpoint provenance metadata).
        splits_path: Path to splits.json (for checkpoint provenance metadata).
        seed: Random seed (for checkpoint provenance metadata).

    Returns:
        Dict with training history and best metrics.
    """
    device = torch.device(config.device)
    encoder = encoder.to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(
        encoder.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
        betas=config.betas,
        eps=config.eps,
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=config.patience // 2
    )

    # Logging
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(checkpoint_dir / "config.json", "w") as f:
        json.dump(asdict(config), f, indent=2)

    # CSV logging - path for appending each epoch
    csv_path = checkpoint_dir / "train_log.csv"
    csv_initialized = False

    # W&B logging
    if config.wandb:
        try:
            import wandb
            wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity,
                config=asdict(config),
                dir=str(checkpoint_dir),
            )
        except ImportError:
            print("wandb not installed, disabling")
            config.wandb = False

    # Training state
    best_val_loss = float("inf")
    patience_counter = 0
    global_step = 0
    history = []

    # Mixed precision: OFF for complex ops (gradients through complex eigendecomposition are unstable)
    # We use float32 throughout for stability
    scaler = None  # No AMP

    # Save initial model (epoch 0) to handle case where no epoch improves
    # Skip in fair_comparison mode
    if not config.fair_comparison:
        save_checkpoint(
            encoder=encoder,
            optimizer=optimizer,
            config=config,
            epoch=-1,
            val_metrics={},
            path=checkpoint_dir / "best_model.pt",
            train_qids=train_qids or [],
            val_qids=val_qids or [],
            data_path=data_path,
            splits_path=splits_path,
            seed=seed,
        )

    # Set up pair training iterator
    pair_loader_iter = iter(train_pair_loader) if train_pair_loader is not None else None

    # curves.csv logging (Phase 2) - one row per epoch with all metrics
    curves_path = checkpoint_dir / "curves.csv"
    curves_initialized = False

    for epoch in range(config.epochs):
        encoder.train()
        epoch_losses = []
        epoch_parts: dict[str, float] = {}

        # Compute order loss weight for this epoch (warmup)
        if config.order_loss_warmup_epochs > 0 and epoch < config.order_loss_warmup_epochs:
            order_loss_weight = config.order_loss_weight * (epoch + 1) / config.order_loss_warmup_epochs
        else:
            order_loss_weight = config.order_loss_weight

        for batch_idx, batch in enumerate(train_loader):
            # Move to device
            for key, val in batch.items():
                if isinstance(val, torch.Tensor):
                    batch[key] = val.to(device)

            optimizer.zero_grad()

            # Unroll single sequences
            unrolled = unroll_sequence(encoder, batch, config)

            # Compute losses (pass epoch for strength floor)
            loss, parts = compute_losses(encoder, batch, unrolled, config, epoch=epoch)

            # Every pair_every_n_steps, also train on order pairs
            if train_pair_loader is not None and global_step % config.pair_every_n_steps == 0:
                if pair_loader_iter is not None:
                    try:
                        pair_batch = next(pair_loader_iter)
                    except StopIteration:
                        pair_loader_iter = iter(train_pair_loader)
                        pair_batch = next(pair_loader_iter)

                # Move pair batch to device
                for key, val in pair_batch.items():
                    if isinstance(val, torch.Tensor):
                        pair_batch[key] = val.to(device)

                # Unroll pair
                unrolled_pair = unroll_sequence_pair(encoder, pair_batch, config)

                # Compute pair loss with warmup weight
                pair_loss, pair_parts = compute_losses_pair(encoder, pair_batch, unrolled_pair, config)
                # Apply warmup to order loss
                if "order_loss" in pair_parts:
                    pair_loss = pair_loss - config.order_loss_weight * pair_parts["order_loss"] + order_loss_weight * pair_parts["order_loss"]
                    pair_parts["order_loss"] = order_loss_weight * pair_parts["order_loss"]

                # Add to total loss
                loss = loss + pair_loss
                parts.update(pair_parts)

            # Backward
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), config.grad_clip)

            optimizer.step()

            # Logging
            epoch_losses.append(loss.item())
            for k, v in parts.items():
                if k not in epoch_parts:
                    epoch_parts[k] = 0.0
                if isinstance(v, Tensor):
                    if v.numel() != 1:
                        continue
                    v_val: float = v.item()
                else:
                    v_val = float(v)
                epoch_parts[k] += v_val

            global_step += 1

            # Per-step logging only if verbose
            if config.verbose and global_step % config.log_interval == 0:
                log_msg = f"Epoch {epoch+1}/{config.epochs} | Step {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}"
                for k, v in parts.items():
                    if isinstance(v, Tensor):
                        if v.numel() != 1:
                            continue
                        log_msg += f" | {k}: {v.item():.4f}"
                    else:
                        log_msg += f" | {k}: {v:.4f}"
                print(log_msg)

        # Validation
        val_metrics = evaluate(encoder, val_loader, config, val_pair_loader)

        # Learning rate scheduling on composite loss (includes order effects)
        val_loss = val_metrics["val_final_kl_floored"]
        order_gap = val_metrics.get("val_order_gap", 0.0)
        order_leak = val_metrics.get("val_order_leak", 0.0)
        composite_loss = val_loss + max(0.0, config.order_gap_target - order_gap) + order_leak
        scheduler.step(composite_loss)

        # Log epoch
        epoch_log = {
            "epoch": epoch + 1,
            "train_loss": float(torch.tensor(epoch_losses).mean()),
            **{f"train_{k}": v for k, v in epoch_parts.items()},
            **val_metrics,
        }
        history.append(epoch_log)

        # Print epoch summary only at log_every interval or final epoch
        is_final_epoch = (epoch == config.epochs - 1) or (patience_counter >= config.patience - 1)
        if (epoch + 1) % config.log_every == 0 or is_final_epoch:
            print(f"\nEpoch {epoch+1}/{config.epochs} Summary:")
            print(f"  Train Loss: {epoch_log['train_loss']:.4f}")
            print(f"  Val Final KL (floored): {val_metrics['val_final_kl_floored']:.4f}")
            print(f"  Val Final KL (raw): {val_metrics['val_final_kl_raw']:.4f}")
            print(f"  Val Argmax Acc: {val_metrics['val_argmax_acc']:.4f}")
            print(f"  Val Neutral TV: {val_metrics['val_neutral_tv']:.4f}")
            print(f"  Val Mean VN Entropy: {val_metrics['val_mean_vn_entropy']:.4f}")
            print(f"  Val Mean Shannon Entropy: {val_metrics['val_mean_shannon_entropy']:.4f}")
            print(f"  Val Mean Norm Shannon Entropy: {val_metrics['val_mean_norm_shannon_entropy']:.4f}")
            print(f"  Val Mean Purity: {val_metrics['val_mean_purity']:.4f}")
            print(f"  Val Mean Coherence L1: {val_metrics['val_mean_coherence_l1']:.4f}")
            print(f"  Val Mean Strength: {val_metrics['val_mean_strength']:.4f}")
            print(f"  Val Mean Born: {val_metrics['val_mean_born']:.4f}")
            if "val_order_gap" in val_metrics:
                print(f"  Val Order Gap: {val_metrics['val_order_gap']:.4f}")
                print(f"  Val Order Leak: {val_metrics['val_order_leak']:.4f}")

        # Anti-gaming check (only print when epoch summary is printed)
        if ((epoch + 1) % config.log_every == 0 or is_final_epoch) and val_metrics["val_mean_strength"] > 0.8 and val_metrics["val_mean_born"] < 0.05:
            print("  WARNING: High strength but low Born probability - possible gaming!")

        # CSV logging (train_log.csv) - open file only for this write (always log every epoch)
        with open(csv_path, "a", newline="") as csv_file:
            if not csv_initialized:
                fieldnames = list(epoch_log.keys())
                csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                csv_writer.writeheader()
                csv_initialized = True
            else:
                csv_writer = csv.DictWriter(csv_file, fieldnames=list(epoch_log.keys()))
            csv_writer.writerow(epoch_log)

        # curves.csv logging (Phase 2) - one row per epoch with all metrics
        with open(curves_path, "a", newline="") as curves_file:
            curves_row = {
                "epoch": epoch + 1,
                "train_loss": epoch_log["train_loss"],
                "train_step_loss": epoch_log.get("train_step_loss", 0.0),
                "train_final_loss": epoch_log.get("train_final_loss", 0.0),
                "train_neutral_loss": epoch_log.get("train_neutral_loss", 0.0),
                "train_order_loss": epoch_log.get("train_order_loss", 0.0),
                "train_strength_reg_loss": epoch_log.get("train_strength_reg_loss", 0.0),
                "train_born_floor_penalty": epoch_log.get("train_born_floor_penalty", 0.0),
                "val_final_kl_floored": val_metrics["val_final_kl_floored"],
                "val_final_kl_raw": val_metrics["val_final_kl_raw"],
                "val_argmax_acc": val_metrics["val_argmax_acc"],
                "val_order_gap": val_metrics.get("val_order_gap", 0.0),
                "val_order_leak": val_metrics.get("val_order_leak", 0.0),
                "val_mean_strength": val_metrics["val_mean_strength"],
                "val_mean_shannon_entropy": val_metrics["val_mean_shannon_entropy"],
                "val_mean_norm_shannon_entropy": val_metrics["val_mean_norm_shannon_entropy"],
                "val_mean_purity": val_metrics["val_mean_purity"],
                "val_mean_vn_entropy": val_metrics["val_mean_vn_entropy"],
                "val_mean_coherence_l1": val_metrics["val_mean_coherence_l1"],
                "val_mean_born": val_metrics["val_mean_born"],
            }
            if not curves_initialized:
                fieldnames = list(curves_row.keys())
                curves_writer = csv.DictWriter(curves_file, fieldnames=fieldnames)
                curves_writer.writeheader()
                curves_initialized = True
            else:
                curves_writer = csv.DictWriter(curves_file, fieldnames=list(curves_row.keys()))
            curves_writer.writerow(curves_row)

        # W&B logging
        if config.wandb:
            import wandb
            wandb.log(epoch_log, step=epoch)

        # Checkpoint - include order effects in model selection
        val_loss = val_metrics["val_final_kl_floored"]
        # Add order term: encourage large gap for should_differ, small leak for should_not_differ
        order_gap = val_metrics.get("val_order_gap", 0.0)
        order_leak = val_metrics.get("val_order_leak", 0.0)
        # Penalty: if should_differ pairs have gap < target, add (target - gap); always penalize leak
        order_penalty = max(0.0, config.order_gap_target - order_gap) + order_leak
        composite_loss = val_loss + order_penalty

        if not config.fair_comparison:
            if composite_loss < best_val_loss - config.min_delta:
                best_val_loss = composite_loss
                patience_counter = 0
                # Save best model
                save_checkpoint(
                    encoder=encoder,
                    optimizer=optimizer,
                    config=config,
                    epoch=epoch,
                    val_metrics=val_metrics,
                    path=checkpoint_dir / "best_model.pt",
                    train_qids=train_qids or [],
                    val_qids=val_qids or [],
                    data_path=data_path,
                    splits_path=splits_path,
                    seed=seed,
                )
                print(f"  -> Saved best model (composite_loss={composite_loss:.4f}, val_final_kl={val_loss:.4f}, order_gap={order_gap:.4f}, order_leak={order_leak:.4f})")
            else:
                patience_counter += 1
                # Only early stop if patience > 0
                if config.patience > 0 and patience_counter >= config.patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        else:
            # In fair_comparison mode: no best model saving, no early stopping
            # Just track best_val_loss for return value
            if composite_loss < best_val_loss:
                best_val_loss = composite_loss

    if config.wandb:
        import wandb
        wandb.finish()

    if not config.fair_comparison:
        # Load best model
        checkpoint = torch.load(checkpoint_dir / "best_model.pt", map_location=device)
        encoder.load_state_dict(checkpoint["model_state_dict"])

        return {
            "history": history,
            "best_val_loss": best_val_loss,
            "best_epoch": checkpoint["epoch"],
            "final_metrics": evaluate(encoder, val_loader, config, val_pair_loader),
        }
    else:
        # Fair comparison: save final-epoch model, then return final epoch metrics
        # (no best model reloading, no early stopping)
        final_epoch = config.epochs - 1
        final_model_path = checkpoint_dir / "final_model.pt"
        final_metrics = history[-1] if history else {}
        save_checkpoint(
            encoder=encoder,
            optimizer=optimizer,
            config=config,
            epoch=final_epoch,
            val_metrics=final_metrics,
            path=final_model_path,
            train_qids=train_qids or [],
            val_qids=val_qids or [],
            data_path=data_path,
            splits_path=splits_path,
            seed=seed,
        )
        print(f"  -> Saved final model to {final_model_path}")

        # Fair comparison: return final epoch metrics from history (no best model reloading)
        # The encoder is already at the final epoch state
        return {
            "history": history,
            "best_val_loss": best_val_loss,
            "best_epoch": config.epochs - 1,  # Final epoch
            "final_metrics": final_metrics,
        }


def run_baseline_comparison(
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    embed_dim: int,
    K_max: int,
) -> dict[str, float | CommutativeEncoder]:
    """Train and evaluate the commutative baseline using the same training loop."""
    print("\n" + "="*60)
    print("Training Commutative Baseline (Diagonal M)")
    print("="*60)

    baseline_encoder = CommutativeEncoder(embed_dim, K_max).to(config.device)

    # Create a config for baseline with same settings
    baseline_config = TrainConfig(
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        weight_decay=config.weight_decay,
        grad_clip=config.grad_clip,
        seed=config.seed,
        device=config.device,
        checkpoint_dir=str(Path(config.checkpoint_dir) / "baseline"),
        wandb=False,
        log_interval=config.log_interval,
        patience=config.patience,
        min_delta=config.min_delta,
        # Use same loss weights
        step_loss_weight=config.step_loss_weight,
        final_loss_weight=config.final_loss_weight,
        neutral_loss_weight=config.neutral_loss_weight,
        strength_reg_weight=config.strength_reg_weight,
        validity_loss_weight=config.validity_loss_weight,
        born_floor_weight=config.born_floor_weight,
        born_floor=config.born_floor,
        strength_cap=config.strength_cap,
    )

    # We need to wrap the baseline encoder to work with unroll_sequence
    # The baseline encoder returns diagonal M, so we can use it directly
    # But we need to handle the mode difference

    # For baseline, we'll do a simplified training using the same loss functions
    optimizer = torch.optim.AdamW(
        baseline_encoder.parameters(),
        lr=baseline_config.lr,
        weight_decay=baseline_config.weight_decay,
    )

    best_val = float("inf")
    for epoch in range(baseline_config.epochs):
        baseline_encoder.train()
        epoch_losses = []

        for batch in train_loader:
            for key, val in batch.items():
                if isinstance(val, torch.Tensor):
                    batch[key] = val.to(config.device)

            optimizer.zero_grad()

            # Unroll with baseline encoder
            B = batch["arg_embs"].shape[0]
            rho = batch["rho_0"].to(config.device)

            for t in range(batch["arg_embs"].shape[1]):
                active = t < batch["seq_lens"]
                if not active.any():
                    break
                arg_emb_t = batch["arg_embs"][active, t]
                stance_embs_active = batch["stance_embs"][active]
                stance_mask_active = batch["stance_mask"][active]

                M, _ = baseline_encoder(arg_emb_t, stance_embs_active, stance_mask_active)
                rho_active = rho[active]
                rho_new, _ = apply_measurement(rho_active, M)
                rho[active] = rho_new

            final_probs = stance_probs(rho)

            # Use masked KL with label smoothing (same as main model)
            loss = masked_kl_div(batch["final_targets"], final_probs, batch["stance_mask"], eps=0.02).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(baseline_encoder.parameters(), baseline_config.grad_clip)
            optimizer.step()

            epoch_losses.append(loss.item())

        # Validate
        baseline_encoder.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                for key, val in batch.items():
                    if isinstance(val, torch.Tensor):
                        batch[key] = val.to(config.device)

                B = batch["arg_embs"].shape[0]
                rho = batch["rho_0"].to(config.device)

                for t in range(batch["arg_embs"].shape[1]):
                    active = t < batch["seq_lens"]
                    if not active.any():
                        break
                    arg_emb_t = batch["arg_embs"][active, t]
                    stance_embs_active = batch["stance_embs"][active]
                    stance_mask_active = batch["stance_mask"][active]

                    M, _ = baseline_encoder(arg_emb_t, stance_embs_active, stance_mask_active)
                    rho_active = rho[active]
                    rho_new, _ = apply_measurement(rho_active, M)
                    rho[active] = rho_new

                final_probs = stance_probs(rho)
                loss = masked_kl_div(batch["final_targets"], final_probs, batch["stance_mask"], eps=0.02).mean()
                val_losses.append(loss.item())

        val_loss = torch.tensor(val_losses).mean().item()
        print(f"  Baseline Epoch {epoch+1}: Val KL = {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss

    return {"baseline_val_final_kl": best_val, "encoder": baseline_encoder}


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train Reflective Reasoner")
    parser.add_argument("--data", type=str, required=True, help="Path to JSONL data file")
    parser.add_argument("--out", type=str, default="runs/exp1", help="Output directory")
    parser.add_argument("--mode", type=str, default="soft_projector", choices=["soft_projector", "full_psd"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", type=str, default="reflective-reasoner")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--no-baseline", action="store_true", help="Skip baseline comparison")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--pair-every", type=int, default=5, help="Train on order pairs every N steps")
    parser.add_argument("--val-on-train", action="store_true", help="Evaluate on the training questions (for overfit checks)")
    parser.add_argument("--strength-init", type=float, default=0.05, help="Initial strength for encoder (default 0.05)")
    parser.add_argument("--init-coherence", type=float, default=0.0, help="Initial coherence for belief state (default 0.0)")
    parser.add_argument("--log-every", type=int, default=10, help="Print epoch summary every N epochs (default 10)")
    parser.add_argument("--verbose", action="store_true", help="Print per-step training logs")
    # Phase 2 options
    parser.add_argument("--prob-floor", type=float, default=1e-4, help="Probability floor for KL divergence (default 1e-4)")
    parser.add_argument("--strength-l1-weight", type=float, default=0.0, help="Additional L1 weight on strength (default 0.0, off)")
    parser.add_argument("--order-loss-warmup-epochs", type=int, default=0, help="Ramp order loss weight 0->1 over this many epochs (default 0, off)")
    parser.add_argument("--strength-floor-epochs", type=int, default=0, help="Enforce strength floor for first N epochs (default 0, off)")
    parser.add_argument("--strength-floor-value", type=float, default=0.1, help="Minimum mean strength during floor epochs (default 0.1)")
    # Phase 6: fixed splits support
    parser.add_argument("--splits", type=str, default=None, help="Path to splits.json for fixed train/val/test splits (protects test split)")

    args = parser.parse_args()

    # Set seeds
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Config
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        checkpoint_dir=args.out,
        wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        run_baseline=not args.no_baseline,
        patience=args.patience,
        pair_every_n_steps=args.pair_every,
        log_every=args.log_every,
        verbose=args.verbose,
        strength_init=args.strength_init,
        init_coherence=args.init_coherence,
        # Phase 2 options
        prob_floor=args.prob_floor,
        strength_l1_weight=args.strength_l1_weight,
        order_loss_warmup_epochs=args.order_loss_warmup_epochs,
        strength_floor_epochs=args.strength_floor_epochs,
        strength_floor_value=args.strength_floor_value,
    )

    # Validation split: "val" by default, "train" if --val-on-train for overfit checks
    val_split = "train" if args.val_on_train else "val"

    # Warn if not using fixed splits (test split not protected)
    if args.splits is None:
        print("WARNING: No --splits file provided. Using random train/val split by seed.")
        print("   The test split is NOT protected - test questions may leak into training!")
        print("   For honest evaluation, create splits with scripts/create_splits.py and pass --splits.")

    # Create encoder
    # Need embed_dim from data; we'll load a sample first
    # For now, assume 384 (all-MiniLM-L6-v2)
    embed_dim = 384
    K_max = 5

    encoder = ArgumentEncoder(
        embed_dim=embed_dim,
        K_max=K_max,
        mode=args.mode,
        strength_init=args.strength_init,
    )

    # Create datasets
    train_dataset = BeliefDataset(
        args.data, encoder, K_max=K_max, split="train", seed=args.seed, device=args.device,
        init_coherence=args.init_coherence, splits_path=args.splits
    )
    val_dataset = BeliefDataset(
        args.data, encoder, K_max=K_max, split=val_split, seed=args.seed, device=args.device,
        init_coherence=args.init_coherence, splits_path=args.splits
    )

    print(f"Train sequences: {len(train_dataset)}")
    print(f"Val sequences: {len(val_dataset)}")

    # Extract question IDs from datasets for checkpoint metadata
    # seq_items are (question, sequence) tuples; question_id is in question["qid"]
    train_qids = [q["qid"] for q, _ in train_dataset.seq_items] if not train_dataset.pair_mode else [q["qid"] for q, _ in train_dataset.pair_items]
    val_qids = [q["qid"] for q, _ in val_dataset.seq_items] if not val_dataset.pair_mode else [q["qid"] for q, _ in val_dataset.pair_items]
    # Deduplicate while preserving order
    train_qids = list(dict.fromkeys(train_qids))
    val_qids = list(dict.fromkeys(val_qids))
    print(f"Train question IDs: {train_qids}")
    print(f"Val question IDs: {val_qids}")

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,  # Keep 0 for Windows compatibility
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # Create pair-mode datasets if order pairs exist in the data
    # Check if any question has order_pairs
    has_order_pairs = False
    with open(args.data, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("order_pairs"):
                has_order_pairs = True
                break

    if has_order_pairs:
        train_pair_dataset = BeliefDataset(
            args.data, encoder, K_max=K_max, split="train", seed=args.seed, device=args.device,
            pair_mode=True, init_coherence=args.init_coherence, splits_path=args.splits
        )
        val_pair_dataset = BeliefDataset(
            args.data, encoder, K_max=K_max, split=val_split, seed=args.seed, device=args.device,
            pair_mode=True, init_coherence=args.init_coherence, splits_path=args.splits
        )

        print(f"Train order pairs: {len(train_pair_dataset)}")
        print(f"Val order pairs: {len(val_pair_dataset)}")

        pair_loader = DataLoader(
            train_pair_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate_pair_fn,
            num_workers=0,
        )
        val_pair_loader = DataLoader(
            val_pair_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=collate_pair_fn,
            num_workers=0,
        )
    else:
        pair_loader = None
        val_pair_loader = None

    # Train
    results = train(encoder, train_loader, val_loader, config, val_pair_loader, pair_loader, train_qids, val_qids, args.data, args.splits, args.seed)

    # Baseline comparison
    if config.run_baseline:
        baseline_results = run_baseline_comparison(train_loader, val_loader, config, embed_dim, K_max)
        baseline_encoder = baseline_results["encoder"]

        # Evaluate baseline on order pairs as well
        if val_pair_loader is not None:
            baseline_metrics = evaluate(baseline_encoder, val_loader, config, val_pair_loader)
            baseline_order_gap = baseline_metrics.get("val_order_gap", 0.0)
            baseline_order_leak = baseline_metrics.get("val_order_leak", 0.0)
        else:
            baseline_order_gap = 0.0
            baseline_order_leak = 0.0

        print("\n" + "="*60)
        print("COMPARISON TABLE")
        print("="*60)
        print(f"Quantum Model:")
        # final_metrics uses val_final_kl_floored, val_final_kl_raw, val_order_gap, val_order_leak
        final_kl = results['final_metrics'].get('val_final_kl_floored', results['final_metrics'].get('val_final_kl', 0.0))
        print(f"  val_final_kl:   {final_kl:.4f}")
        print(f"  val_order_gap:  {results['final_metrics'].get('val_order_gap', 0.0):.4f}")
        print(f"  val_order_leak: {results['final_metrics'].get('val_order_leak', 0.0):.4f}")
        print(f"Commutative Baseline:")
        print(f"  val_final_kl:   {baseline_results['baseline_val_final_kl']:.4f}")
        print(f"  val_order_gap:  {baseline_order_gap:.4f} (expected ~0 by construction)")
        print(f"  val_order_leak: {baseline_order_leak:.4f} (expected ~0 by construction)")
        if final_kl < baseline_results['baseline_val_final_kl']:
            print("-> Quantum model BEATS baseline on final KL!")
        else:
            print("-> Quantum model does NOT beat baseline on final KL (valid finding)")
        print("="*60)

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
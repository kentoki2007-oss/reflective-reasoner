"""
Reflective Reasoner - Belief State Module

Quantum-inspired belief states for reflective reasoning.
"""

from belief.state import (
    DensityMatrix,
    init_state,
    pure_state,
    is_valid,
    project_to_valid,
    apply_measurement,
    stance_probs,
    von_neumann_entropy,
    normalized_entropy,
    conflict,
    coherence_l1,
    BeliefState,
)

from belief.encoder import ArgumentEncoder, embed_texts
from belief.losses import TrainConfig
from belief.train import (
    BeliefDataset,
    collate_fn,
    collate_pair_fn,
    unroll_sequence,
    unroll_sequence_pair,
    compute_losses,
    compute_losses_pair,
    evaluate,
    train,
    CommutativeEncoder,
)

__all__ = [
    # state
    "DensityMatrix",
    "init_state",
    "pure_state",
    "is_valid",
    "project_to_valid",
    "apply_measurement",
    "stance_probs",
    "von_neumann_entropy",
    "normalized_entropy",
    "conflict",
    "coherence_l1",
    "BeliefState",
    # encoder
    "ArgumentEncoder",
    "embed_texts",
    # losses
    "TrainConfig",
    # train
    "BeliefDataset",
    "collate_fn",
    "collate_pair_fn",
    "unroll_sequence",
    "unroll_sequence_pair",
    "compute_losses",
    "compute_losses_pair",
    "evaluate",
    "train",
    "CommutativeEncoder",
]

__version__ = "0.1.0"
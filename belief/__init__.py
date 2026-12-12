"""
Reflective Reasoner - Belief State Module

Quantum-inspired belief states for reflective reasoning.
"""

from belief.data_augmentation import (
    augment_training_batch,
    curriculum_scheduler,
    gradient_monitor,
    inject_embedding_noise,
    label_smooth_targets,
    mixup_embeddings,
    sequence_reorder,
    stance_probs_to_soft_targets,
)
from belief.encoder import ArgumentEncoder, embed_texts
from belief.losses import TrainConfig
from belief.state import (
    BeliefState,
    DensityMatrix,
    apply_measurement,
    coherence_l1,
    conflict,
    init_state,
    is_valid,
    normalized_entropy,
    project_to_valid,
    pure_state,
    stance_probs,
    von_neumann_entropy,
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
    # data_augmentation
    "mixup_embeddings",
    "sequence_reorder",
    "inject_embedding_noise",
    "label_smooth_targets",
    "stance_probs_to_soft_targets",
    "gradient_monitor",
    "curriculum_scheduler",
    "augment_training_batch",
]

__version__ = "0.1.0"

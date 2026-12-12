#!/usr/bin/env python3
"""
Replicate the demo's Order Swap Test with trained (quantum) vs commutative
checkpoints, reporting the mean TV distance (order-swap gap) for each.

Mirrors demo/app.py::run_order_swap_test:
  seq_a = [support stance0 s=0.6, support stance1 s=0.6]
  seq_b = reversed(seq_a)
  n_trials = 5
"""
import sys
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from belief.checkpoint import load_encoder_only
from belief.losses import TrainConfig
from eval.harness import (
    BeliefWithCollapse, BeliefCommutative, FakeLM, order_swap_test,
)

QUANTUM_CKPT = Path("runs/smoke_quantum/best_model.pt")
COMMUTATIVE_CKPT = Path("runs/test_baseline/best_model.pt")

QUESTION = {
    "qid": "demo_order_swap",
    "question": "Is morality objective or subjective?",
    "stances": ["Moral realism", "Moral relativism", "Error theory"],
    "prior": [0.3, 0.4, 0.3],
}

STANCES = QUESTION["stances"]
SEQ_A = [
    {"text": f"Argument for {STANCES[0]}", "kind": "support", "target_stance": 0, "strength": 0.6},
    {"text": f"Argument for {STANCES[1]}", "kind": "support", "target_stance": 1, "strength": 0.6},
]
SEQ_B = list(reversed(SEQ_A))


def make_system(encoder, system_type):
    config = TrainConfig(epochs=1, batch_size=4, lr=1e-3, device="cpu")
    lm = FakeLM(seed=42)
    if system_type == "quantum":
        return BeliefWithCollapse(
            encoder, config, lm,
            collapse_threshold=0.45, trigger="conflict", post_collapse="soft",
            selection="argmax", leak=0.05, refractory_steps=2,
            reopen_threshold=0.01, reopen_drop=0.25, temperature=1.0,
        )
    else:
        return BeliefCommutative(encoder, config, lm, device="cpu")


def run(ckpt_path, label):
    print(f"=== {label} ===")
    print(f"Checkpoint: {ckpt_path}")
    encoder = load_encoder_only(ckpt_path, device="cpu")
    print(f"Encoder: mode={encoder.mode}, K_max={encoder.K_max}, embed_dim={encoder.embed_dim}")

    def factory():
        return make_system(encoder, label)

    result = order_swap_test(factory, QUESTION, SEQ_A, SEQ_B, n_trials=5,
                             metric_source="expressed")
    print(f"System: {result.system_name}")
    print(f"Mean TV distance (order-swap gap): {result.metrics['mean_tv_distance']:.6f}")
    print(f"Std TV distance: {result.metrics['std_tv_distance']:.6f}")
    print(f"TV distances: {[round(t, 6) for t in result.details['tv_distances']]}")
    print()


def main():
    run(QUANTUM_CKPT, "quantum")
    run(COMMUTATIVE_CKPT, "commutative")


if __name__ == "__main__":
    main()

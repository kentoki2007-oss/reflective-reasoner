"""
OR-inspired collapse rule module for Reflective Reasoner.

This module implements an inference-only collapse mechanism inspired by
objective-reduction models (Diósi-Penrose style). A belief state with high
internal tension (entropy or conflict) can "collapse" to a definite stance
without external prompting.

IMPORTANT: Collapse is non-differentiable and is INFERENCE-ONLY.
Training (in belief/train.py) will NOT use this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from belief._tensor_utils import normalized_shannon_entropy
from belief.state import (
    BeliefState,
    conflict,
    is_valid,
    normalized_entropy,
    project_to_valid,
    pure_state,
    stance_probs,
)

TriggerMode = Literal["entropy", "shannon", "conflict", "coherence_time"]
SelectionMode = Literal["argmax", "sample"]
PostCollapseMode = Literal["pure", "soft"]


@dataclass
class CollapseRule:
    """
    OR-inspired collapse rule for belief states.

    This implements an inference-only mechanism where a belief in superposition
    with high internal tension spontaneously resolves to a single stance.

    Attributes:
        trigger: What triggers collapse.
            - "entropy": collapse when normalized von Neumann entropy(rho) >= threshold
            - "shannon": collapse when normalized Shannon entropy of stance probs >= threshold
            - "conflict": collapse when conflict(rho) >= threshold (DEFAULT; works with pure states)
            - "coherence_time": accumulate tension tau += normalized_entropy(rho) * dt;
              collapse when tau >= threshold (reset tau after collapse)
        threshold: Float threshold for the trigger.
            For "conflict" trigger, max meaningful value is 1 - 1/K (e.g., 0.667 for K=3, 0.8 for K=5).
            If threshold exceeds this, a one-time UserWarning is emitted on first check.
        selection: How to pick the collapsed stance.
            - "argmax": pick stance with highest probability
            - "sample": sample from stance_probs using generator
        temperature: Temperature for sampling (default 1.0). Higher = more uniform.
        post_collapse: What happens to rho after collapse.
            - "pure": rho becomes |k><k| (pure state)
            - "soft": rho = (1-leak)*|k><k| + leak*previous_diagonal
              (leaves room to re-open, default leak=0.05)
        leak: Leak parameter for "soft" post_collapse (default 0.05).
        refractory_steps: After a collapse, no new collapse can trigger for this
            many updates (default 2).
        reopen_threshold: If a later argument's Born probability is below this
            value, the evidence was highly surprising, so lift the collapse flag
            and allow the state to evolve again. Event type "reopened" is logged.
            Note: For soft projector M = (1-s)I + s|v><v|, born_prob = tr(rho M^2) >= (1-s)^2.
            With s=0.5 this is >= 0.25, so reopen_threshold=0.01 can never be met for typical strengths.
            Only very strong arguments (strength > ~0.9) can produce low enough born_prob.
        reopen_drop: If the probability of the collapsed stance drops by more than this
            value across a single update, reopen the state (default 0.25).
            This provides a practical reopen criterion that works for moderate strengths.
    """

    trigger: TriggerMode = "conflict"
    threshold: float = 0.8
    selection: SelectionMode = "argmax"
    temperature: float = 1.0
    post_collapse: PostCollapseMode = "soft"
    leak: float = 0.05
    refractory_steps: int = 2
    reopen_threshold: float = 0.01
    reopen_drop: float = 0.25

    def __post_init__(self):
        """Validate parameters on creation."""
        if self.trigger not in ("entropy", "shannon", "conflict", "coherence_time"):
            raise ValueError(f"trigger must be 'entropy', 'shannon', 'conflict', or 'coherence_time', got {self.trigger}")
        if self.selection not in ("argmax", "sample"):
            raise ValueError(f"selection must be 'argmax' or 'sample', got {self.selection}")
        if self.post_collapse not in ("pure", "soft"):
            raise ValueError(f"post_collapse must be 'pure' or 'soft', got {self.post_collapse}")
        if not 0 <= self.leak <= 1:
            raise ValueError(f"leak must be in [0, 1], got {self.leak}")
        if self.refractory_steps < 0:
            raise ValueError(f"refractory_steps must be >= 0, got {self.refractory_steps}")
        if self.threshold < 0:
            raise ValueError(f"threshold must be >= 0, got {self.threshold}")
        if self.reopen_threshold < 0:
            raise ValueError(f"reopen_threshold must be >= 0, got {self.reopen_threshold}")
        if not 0 <= self.reopen_drop <= 1:
            raise ValueError(f"reopen_drop must be in [0, 1], got {self.reopen_drop}")
        if self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")

        # Internal state for coherence_time trigger
        self._tau: float = 0.0
        # Internal state for refractory period
        self._refractory_remaining: int = 0
        # Track if we've already warned about conflict threshold > 1 - 1/K
        self._conflict_threshold_warned: bool = False

    def check(
        self,
        state: BeliefState,
        born_prob: float | None = None,
        probs_before: list[float] | None = None,
        generator: torch.Generator | None = None,
    ) -> dict | None:
        """
        Check if the belief state should collapse or reopen.

        Args:
            state: The BeliefState to check.
            born_prob: Born probability from the last measurement (for reopening).
            probs_before: Stance probabilities just before the latest measurement
                (for reopen_drop criterion). If provided, enables the committed-stance-drop
                reopen check when state.collapsed is True.
            generator: Optional torch.Generator for reproducible sampling.

        Returns:
            None if nothing happens, otherwise an event dict with keys:
                - type: "collapse" or "reopened"
                - index: Collapsed stance index
                - stance: Stance description
                - probs_before: Stance probabilities before collapse (or before reopen)
                - entropy_before: Normalized entropy before collapse (or before reopen)
                - trigger_value: The value that triggered the event
                - step: Current history length (step index)
        """
        # Check for reopening: if collapsed and a surprising argument arrives
        if state.collapsed:
            reopened = False
            trigger_val = None

            # Criterion 1: Born probability below threshold (for very strong arguments, strength > ~0.9)
            if born_prob is not None and born_prob < self.reopen_threshold:
                reopened = True
                trigger_val = born_prob

            # Criterion 2: Committed stance probability dropped by more than reopen_drop
            # This works for moderate strengths where born_prob criterion never fires
            if not reopened and probs_before is not None and state.collapsed_index is not None:
                current_probs = stance_probs(state.rho).tolist()
                dropped = probs_before[state.collapsed_index] - current_probs[state.collapsed_index]
                if dropped > self.reopen_drop:
                    reopened = True
                    trigger_val = dropped

            if reopened:
                event = {
                    "type": "reopened",
                    "index": state.collapsed_index,
                    "stance": state.stances[state.collapsed_index] if state.collapsed_index is not None else None,
                    "probs_before": probs_before if probs_before is not None else stance_probs(state.rho).tolist(),
                    "entropy_before": normalized_entropy(state.rho).item(),
                    "trigger_value": trigger_val,
                    "step": len(state.history),
                }
                state.collapsed = False
                state.collapsed_index = None
                state.history.append(event)
                # Set refractory on reopen so the state has time to settle before collapsing again
                self._refractory_remaining = self.refractory_steps
                return event

            # If still collapsed (and not reopened), no further collapse possible
            return None

        # If in refractory period, skip collapse check
        if self._refractory_remaining > 0:
            self._refractory_remaining -= 1
            return None

        # Compute trigger value based on mode (compute entropy only once per mode)
        if self.trigger == "entropy":
            trigger_value = normalized_entropy(state.rho).item()
            # Warn if using entropy trigger with near-pure state (von Neumann entropy ~ 0)
            if trigger_value < 0.05:
                import warnings
                warnings.warn(
                    f"CollapseRule: trigger='entropy' with near-pure state (von Neumann entropy={trigger_value:.4f}). "
                    "Entropy trigger will never fire on pure states. "
                    "Consider using trigger='conflict' (default) or trigger='shannon' instead.",
                    UserWarning,
                    stacklevel=2
                )
        elif self.trigger == "shannon":
            trigger_value = normalized_shannon_entropy(stance_probs(state.rho)).item()
            # Warn if using shannon trigger with near-pure state (Shannon entropy ~ 0)
            if trigger_value < 0.05:
                import warnings
                warnings.warn(
                    f"CollapseRule: trigger='shannon' with near-pure state (normalized Shannon entropy={trigger_value:.4f}). "
                    "Shannon trigger will never fire on pure states. "
                    "Consider using trigger='conflict' (default) instead.",
                    UserWarning,
                    stacklevel=2
                )
        elif self.trigger == "conflict":
            trigger_value = conflict(state.rho).item()
            # Validate conflict threshold against maximum possible value (1 - 1/K)
            K = state.rho.shape[-1]
            max_conflict = 1.0 - 1.0 / K
            if self.threshold > max_conflict and not self._conflict_threshold_warned:
                import warnings
                warnings.warn(
                    f"CollapseRule: trigger='conflict' threshold={self.threshold:.3f} exceeds maximum possible "
                    f"conflict for K={K} (max={max_conflict:.3f}). Collapse can never fire with this threshold. "
                    f"Consider lowering threshold to <= {max_conflict:.3f}.",
                    UserWarning,
                    stacklevel=2
                )
                self._conflict_threshold_warned = True
        else:  # coherence_time
            # dt = 1 per update (could be made configurable)
            dt = 1.0
            entropy_val = normalized_entropy(state.rho).item()
            self._tau += entropy_val * dt
            trigger_value = self._tau

        # Check if threshold is met
        if trigger_value < self.threshold:
            return None

        # Collapse triggered!
        probs = stance_probs(state.rho)
        probs_list = probs.tolist()

        # Select stance index
        if self.selection == "argmax":
            index = int(probs.argmax().item())
        else:  # sample
            # Apply temperature
            if self.temperature != 1.0:
                logits = torch.log(probs + 1e-12) / self.temperature
                probs_sample = torch.softmax(logits, dim=-1)
            else:
                probs_sample = probs
            # Sample
            if generator is not None:
                index = int(torch.multinomial(probs_sample, 1, generator=generator).item())
            else:
                index = int(torch.multinomial(probs_sample, 1).item())

        stance = state.stances[index]
        entropy_before = normalized_entropy(state.rho).item()

        # Apply post-collapse transformation
        K = state.rho.shape[-1]
        if self.post_collapse == "pure":
            # Pure state |k><k|
            state.rho = pure_state(index, K, dtype=state.rho.dtype, device=state.rho.device)
        else:  # soft
            # rho = (1-leak)*|k><k| + leak * previous_diagonal
            pure_k = pure_state(index, K, dtype=state.rho.dtype, device=state.rho.device)
            # Previous diagonal as a density matrix (classical mixture)
            prev_diag = torch.diag(torch.diagonal(state.rho).real).to(dtype=state.rho.dtype)
            state.rho = (1 - self.leak) * pure_k + self.leak * prev_diag
            # Renormalize trace to 1 (numerical safety)
            trace = torch.trace(state.rho).real
            state.rho = state.rho / trace

        # Validate the new rho
        if not is_valid(state.rho).item():
            # Should not happen, but project to valid if it does
            state.rho = project_to_valid(state.rho)

        # Update state
        state.collapsed = True
        state.collapsed_index = index

        # Reset tau for coherence_time trigger
        if self.trigger == "coherence_time":
            self._tau = 0.0

        # Set refractory period
        self._refractory_remaining = self.refractory_steps

        # Create and log event
        event = {
            "type": "collapse",
            "index": index,
            "stance": stance,
            "probs_before": probs_list,
            "entropy_before": entropy_before,
            "trigger_value": trigger_value,
            "step": len(state.history),
        }
        state.history.append(event)

        return event

    def reset(self) -> None:
        """Reset internal state (tau and refractory counter)."""
        self._tau = 0.0
        self._refractory_remaining = 0


def run_sequence(
    state: BeliefState,
    measurements: list[tuple[str, Tensor]],
    rule: CollapseRule,
    generator: torch.Generator | None = None,
) -> tuple[list[dict], list[float]]:
    """
    Apply a sequence of measurements to a belief state, checking for collapse after each.

    Args:
        state: Initial BeliefState (will be mutated).
        measurements: List of (label, M) pairs where M is a (K, K) measurement operator.
        rule: CollapseRule instance to use.
        generator: Optional torch.Generator for reproducible sampling.

    Returns:
        Tuple of (events, entropy_trace):
            - events: List of event dicts (collapse or reopened) that occurred.
            - entropy_trace: List of normalized entropy values after each measurement.
    """
    events = []
    entropy_trace = []

    for label, M in measurements:
        # Capture probs_before BEFORE applying measurement
        probs_before = stance_probs(state.rho).tolist()

        # Apply measurement and record in history
        state.update(M, label=label)

        # Get the born_prob from the history entry (now a plain float)
        born_prob_val = state.history[-1]["born_prob"]

        entropy_trace.append(state.history[-1]["entropy_after"])

        # Check for collapse/reopen with probs_before for reopen_drop criterion
        event = rule.check(state, born_prob=born_prob_val, probs_before=probs_before, generator=generator)
        if event is not None:
            events.append(event)

    return events, entropy_trace

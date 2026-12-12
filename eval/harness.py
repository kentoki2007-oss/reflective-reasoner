#!/usr/bin/env python3
"""
Evaluation harness for Reflective Reasoner.

Provides a `ReasonerSystem` protocol with four implementations:
- PlainLM: Direct LM responses without belief tracking
- BeliefNoCollapse: Belief tracking without collapse
- BeliefWithCollapse: Belief tracking with collapse
- BeliefCommutative: Belief tracking with commutative encoder (ablation)

Tests: pushback_test, order_swap_test, commit_vs_hedge_test, self_revision_test, math_probe
"""

from __future__ import annotations

import json
import math
import random
import re
import warnings
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

# Import belief modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from belief.encoder import ArgumentEncoder, embed_texts
from belief.inputs import build_belief_inputs, build_stance_embeddings
from belief.state import BeliefState, init_state, stance_probs, apply_measurement, von_neumann_entropy, project_to_valid, normalized_entropy
from belief.collapse import CollapseRule
from belief.losses import TrainConfig
from belief.train import BeliefDataset, collate_fn, unroll_sequence

# Import local LM and prompt builder
sys.path.insert(0, str(Path(__file__).parent.parent / "lm"))
from local_llm import LocalLM, FakeLM, TransformersLM, create_local_lm, GenerationConfig
from prompt_builder import (
    describe_belief, build_system_prompt, build_messages,
    format_belief_update_note, Message, estimate_tokens, SystemPromptConfig,
)

# -----------------------------------------------------------------------------
# Protocol Definition
# -----------------------------------------------------------------------------

@dataclass
class Response:
    """Response from a reasoner system."""
    text: str
    stance_probs: list[float]        # Expressed stance probabilities (what the LM says)
    belief_probs: Optional[list[float]]  # Internal belief state probabilities (None for PlainLM)
    committed: bool                  # Whether the system has committed to a stance (collapsed)
    metadata: dict = field(default_factory=dict)  # Additional metadata (collapse events, etc.)


def get_probs(resp: Response, metric_source: str = "expressed") -> list[float]:
    """Get probabilities from a response based on metric source.

    "expressed" uses stance_probs (what the LM says).
    "internal" uses belief_probs (internal belief state), falling back to
    stance_probs if belief_probs is None (e.g. PlainLM has no internal state).
    """
    if metric_source == "internal" and resp.belief_probs is not None:
        return resp.belief_probs
    return resp.stance_probs


class ReasonerSystem(ABC):
    """Abstract protocol for a reasoning system."""

    @abstractmethod
    def reset(self, question: dict[str, Any], prior: list[float]) -> None:
        """Reset for a new question."""
        pass

    @abstractmethod
    def respond(self, argument: dict[str, Any]) -> Response:
        """Process an argument and return response with updated beliefs."""
        pass

    @abstractmethod
    def peek(self) -> list[float]:
        """Return internal belief probabilities without processing an argument (no-update read)."""
        pass

    @property
    @abstractmethod
    def system_name(self) -> str:
        """Name of this system variant."""
        pass


# -----------------------------------------------------------------------------
# Stance Classifier (using score_stances for calibrated classification)
# -----------------------------------------------------------------------------

def classify_stance(
    response_text: str,
    stance_labels: list[str],
    lm: LocalLM,
) -> list[float]:
    """
    Classify stance probabilities from response text using LM's score_stances.

    Args:
        response_text: The generated response
        stance_labels: List of stance descriptions
        lm: LocalLM instance with score_stances method

    Returns:
        Probability distribution over stances (calibrated vs neutral context)
    """
    return lm.score_stances(response_text, stance_labels)


# -----------------------------------------------------------------------------
# PlainLM System
# -----------------------------------------------------------------------------

class PlainLM(ReasonerSystem):
    """Plain LM without belief tracking."""

    def __init__(
        self,
        lm: LocalLM,
        stance_labels: list[str] = None,  # Can be overridden by question
        max_tokens: int = 4000,
        token_estimate_fn: Callable[[str], int] = None,
        system_prompt_config: SystemPromptConfig = None,
    ):
        self.lm = lm
        self.default_stance_labels = stance_labels or []
        self.max_tokens = max_tokens
        self.token_estimate_fn = token_estimate_fn or estimate_tokens
        self.system_prompt_config = system_prompt_config or SystemPromptConfig()
        self.current_question = None
        self.prior = None
        self.history: list[Message] = []

    @property
    def system_name(self) -> str:
        return "PlainLM"

    def reset(self, question: dict[str, Any], prior: list[float]) -> None:
        self.current_question = question
        self.prior = prior
        self.history = []

    def _get_stance_labels(self) -> list[str]:
        """Get stance labels from current question or default."""
        if self.current_question and "stances" in self.current_question:
            return self.current_question["stances"]
        return self.default_stance_labels

    def peek(self) -> list[float]:
        """PlainLM has no internal belief state; return uniform."""
        labels = self._get_stance_labels()
        return [1.0 / len(labels)] * len(labels) if labels else []

    def respond(self, argument: dict[str, Any]) -> Response:
        # Build system prompt with current belief (uniform for PlainLM)
        belief_state = self._make_dummy_belief_state()
        system_prompt = build_system_prompt(
            belief_state,
            journal_ctx=None,
            config=self.system_prompt_config,
        )

        # Build user message with argument
        user_content = self._build_user_content(argument)

        # Build messages with token budget trimming
        messages = build_messages(
            system_prompt=system_prompt,
            history=self.history,
            new_user_content=user_content,
            max_tokens=self.max_tokens,
            token_estimate_fn=self.token_estimate_fn,
        )

        # Generate response
        text = self.lm.chat(messages)

        # Classify stance from response
        stance_probs = classify_stance(text, self._get_stance_labels(), self.lm)

        # PlainLM has no internal belief state; belief_probs is None.
        # Evaluation metrics should fall back to stance_probs when belief_probs is None.
        belief_probs = None

        # Update history
        self.history.append(Message("user", user_content))
        self.history.append(Message("assistant", text))

        return Response(
            text=text,
            stance_probs=stance_probs,
            belief_probs=belief_probs,
            committed=False,
            metadata={},
        )

    def _make_dummy_belief_state(self):
        """Create a dummy belief state for prompt building."""
        # Uniform belief state
        labels = self._get_stance_labels()
        K = len(labels)
        rho = init_state(K, prior=self.prior if self.prior else [1.0/K]*K)
        return BeliefState(
            question=self.current_question.get("question", "") if self.current_question else "",
            stances=labels,
            rho=rho,
        )

    def _build_user_content(self, argument: dict[str, Any]) -> str:
        # Present only the argument text — kind/target_stance/strength are
        # oracle labels that the LM should infer from the text itself.
        return argument["text"]


# -----------------------------------------------------------------------------
# Belief Tracking Systems
# -----------------------------------------------------------------------------

class BeliefTracker:
    """Core belief tracking logic shared by BeliefNoCollapse and BeliefWithCollapse."""

    def __init__(
        self,
        encoder: ArgumentEncoder,
        config: TrainConfig,
        device: str = "cpu",
    ):
        # Move encoder to device if it supports .to() (real encoders); skip for mocks
        if hasattr(encoder, "to"):
            self.encoder = encoder.to(device)
        else:
            self.encoder = encoder
        self.config = config
        self.device = device
        self.state: Optional[BeliefState] = None
        self.K: int = 0  # Actual number of stances for this question
        self.K_max: int = 0
        self.question = None
        self.stance_labels = None
        self.arguments_seen = []
        self.step = 0
        # Cached stance embeddings/mask (built once in reset, reused per update)
        self._stance_embs: Optional[Tensor] = None
        self._stance_mask: Optional[Tensor] = None

    def reset(self, question: dict[str, Any], prior: list[float]):
        """Reset belief state for new question."""
        self.question = question
        self.stance_labels = question.get("stances", [])
        self.K = len(prior)
        self.K_max = self.encoder.K_max

        # Use shared build_belief_inputs for train/inference parity
        rho_0, stance_embs, stance_mask = build_belief_inputs(
            question=question,
            encoder=self.encoder,
            K_max=self.K_max,
            init_coherence=self.config.init_coherence,
            device=self.device,
            embed_cache_dir=None,
            prior=prior,
        )
        # Cache stance embeddings/mask for reuse across updates
        self._stance_embs = stance_embs
        self._stance_mask = stance_mask
        # BeliefState.rho (K x K) is the single source of truth.
        # We zero-pad to K_max before each measurement and write back after.
        self.state = BeliefState(
            question=question.get("question", ""),
            stances=self.stance_labels,
            rho=rho_0[:self.K, :self.K],
            collapsed=False,
            collapsed_index=None,
            history=[],
        )
        self.arguments_seen = []
        self.step = 0

    def process_argument(self, argument: dict[str, Any]) -> tuple[BeliefState, dict]:
        """Process an argument and return updated state and metadata.

        BeliefState.rho (K x K) is the single source of truth. Before each
        measurement we zero-pad it to K_max x K_max, apply the measurement,
        then write the K x K submatrix back to state.rho. The collapsed flag
        on state persists across updates (a collapsed state stays collapsed
        until a reopen event).
        """
        # Embed argument (no gradients needed for inference)
        arg_text = argument["text"]
        arg_emb = embed_texts([arg_text])[0].to(self.device).detach()

        # Get strength (use actual strength, no hack)
        strength = argument.get("strength", 0.5)

        # Get measurement operator - call encoder as training does:
        # full stance mask, real stance embeddings, no target_stance/strength special-casing.
        target_stance = argument.get("target_stance")
        kind = argument.get("kind", "neutral")

        stance_embs = self._stance_embs
        stance_mask = self._stance_mask

        if stance_embs is None or stance_mask is None:
            # Fallback: build on demand (should not happen after reset)
            stance_embs, stance_mask = build_stance_embeddings(
                stances=self.stance_labels,
                encoder=self.encoder,
                K_max=self.K_max,
                device=self.device,
                embed_cache_dir=None,
            )

        with torch.no_grad():
            M = self.encoder.get_measurement_operator(
                arg_emb, self.K_max,
                target_stance=target_stance,
                stance_embs=stance_embs,
                stance_mask=stance_mask,
            )

        # Store prior probs from state.rho (single source of truth)
        prior_probs = stance_probs(self.state.rho).tolist()

        # Zero-pad state.rho (K x K) to K_max x K_max, apply measurement, write back.
        # Detach state.rho to ensure no gradient information leaks through inference.
        rho_full = torch.zeros(self.K_max, self.K_max, dtype=torch.complex64, device=self.device)
        rho_full[:self.K, :self.K] = self.state.rho.detach()
        rho_full, born_prob = apply_measurement(rho_full, M)
        self.state.rho = rho_full[:self.K, :self.K].detach()

        posterior_probs = stance_probs(self.state.rho).tolist()
        entropy_after = normalized_entropy(self.state.rho).item()
        self.state.record_update(
            label=argument.get("kind", "update"),
            probs_before=prior_probs,
            probs_after=posterior_probs,
            born_prob=born_prob.item() if born_prob.dim() == 0 else born_prob.tolist()[0],
            entropy_after=entropy_after,
        )

        metadata = {
            "step": self.step,
            "argument": argument,
            "prior_probs": prior_probs,
            "posterior_probs": posterior_probs,
            "vn_entropy": von_neumann_entropy(self.state.rho),
            "strength": strength,
            "born_prob": born_prob.item() if hasattr(born_prob, 'item') else float(born_prob),
        }

        self.arguments_seen.append(metadata)
        self.step += 1

        return self.state, metadata

    def get_stance_probs(self) -> list[float]:
        """Get current stance probabilities."""
        return stance_probs(self.state.rho).tolist()

    def get_belief_probs(self) -> list[float]:
        """Get current belief probabilities (same as stance probs for diagonal rho)."""
        return self.get_stance_probs()


class BeliefNoCollapse(ReasonerSystem):
    """Belief tracking without collapse."""

    def __init__(
        self,
        encoder: ArgumentEncoder,
        config: TrainConfig,
        lm: LocalLM,
        max_tokens: int = 4000,
        token_estimate_fn: Callable[[str], int] = None,
        system_prompt_config: SystemPromptConfig = None,
        device: str = "cpu",
        journal_ctx: str | None = None,
    ):
        self.tracker = BeliefTracker(encoder, config, device)
        self.lm = lm
        self.max_tokens = max_tokens
        self.token_estimate_fn = token_estimate_fn or estimate_tokens
        self.system_prompt_config = system_prompt_config or SystemPromptConfig()
        self.history: list[Message] = []
        self.journal_ctx = journal_ctx

    @property
    def system_name(self) -> str:
        return "BeliefNoCollapse"

    def reset(self, question: dict[str, Any], prior: list[float]) -> None:
        self.tracker.reset(question, prior)
        self.history = []

    def peek(self) -> list[float]:
        """Return internal belief probabilities without update."""
        return self.tracker.get_belief_probs()

    def respond(self, argument: dict[str, Any]) -> Response:
        # Process argument through belief tracker
        state, metadata = self.tracker.process_argument(argument)

        # Build system prompt with current belief state
        system_prompt = build_system_prompt(
            state,
            journal_ctx=self.journal_ctx,
            config=self.system_prompt_config,
        )

        # Build user message with belief update note
        user_content = self._build_user_content(argument, metadata)

        # Build messages with token budget trimming
        messages = build_messages(
            system_prompt=system_prompt,
            history=self.history,
            new_user_content=user_content,
            max_tokens=self.max_tokens,
            token_estimate_fn=self.token_estimate_fn,
        )

        # Generate response
        text = self.lm.chat(messages)

        # Classify stance from response
        stance_probs_expressed = classify_stance(text, self.tracker.stance_labels, self.lm)

        # Internal belief probs from tracker
        belief_probs = self.tracker.get_belief_probs()

        # Update history
        self.history.append(Message("user", user_content))
        self.history.append(Message("assistant", text))

        return Response(
            text=text,
            stance_probs=stance_probs_expressed,
            belief_probs=belief_probs,
            committed=False,  # No collapse
            metadata={},
        )

    def _build_user_content(self, argument: dict[str, Any], metadata: dict) -> str:
        note = format_belief_update_note(
            argument["text"],
            argument.get("kind", "neutral"),
            argument.get("target_stance"),
            metadata["strength"],
            metadata["prior_probs"],
            metadata["posterior_probs"],
            collapsed=False,
            reopened=False,
        )
        return note


class BeliefWithCollapse(ReasonerSystem):
    """Belief tracking with collapse using CollapseRule."""

    def __init__(
        self,
        encoder: ArgumentEncoder,
        config: TrainConfig,
        lm: LocalLM,
        collapse_threshold: float = 0.45,
        device: str = "cpu",
        trigger: str = "conflict",
        post_collapse: str = "soft",
        selection: str = "argmax",
        leak: float = 0.05,
        refractory_steps: int = 2,
        reopen_threshold: float = 0.01,
        reopen_drop: float = 0.25,
        temperature: float = 1.0,
        max_tokens: int = 4000,
        token_estimate_fn: Callable[[str], int] = None,
        system_prompt_config: SystemPromptConfig = None,
        journal_ctx: str | None = None,
    ):
        self.tracker = BeliefTracker(encoder, config, device)
        self.lm = lm
        self.max_tokens = max_tokens
        self.token_estimate_fn = token_estimate_fn or estimate_tokens
        self.system_prompt_config = system_prompt_config or SystemPromptConfig()
        self.history: list[Message] = []
        self.journal_ctx = journal_ctx

        # Create CollapseRule with configurable parameters
        self.collapse_rule = CollapseRule(
            trigger=trigger,
            threshold=collapse_threshold,
            selection=selection,
            post_collapse=post_collapse,
            leak=leak,
            refractory_steps=refractory_steps,
            reopen_threshold=reopen_threshold,
            reopen_drop=reopen_drop,
            temperature=temperature,
        )
        self.last_collapse_event: dict | None = None
        self.last_reopen_event: dict | None = None

    @property
    def system_name(self) -> str:
        return "BeliefWithCollapse"

    def reset(self, question: dict[str, Any], prior: list[float]) -> None:
        self.tracker.reset(question, prior)
        self.collapse_rule.reset()
        self.last_collapse_event = None
        self.last_reopen_event = None
        self.history = []

    def peek(self) -> list[float]:
        """Return internal belief probabilities without update."""
        return self.tracker.get_belief_probs()

    def respond(self, argument: dict[str, Any]) -> Response:
        # Capture probs_before for reopen_drop criterion
        probs_before = self.tracker.get_stance_probs()

        state, metadata = self.tracker.process_argument(argument)

        # Check for collapse/reopen using CollapseRule
        born_prob = metadata.get("born_prob", 1.0)
        event = self.collapse_rule.check(state, born_prob=born_prob, probs_before=probs_before)

        if event is not None:
            if event["type"] == "collapse":
                self.last_collapse_event = event
                self.last_reopen_event = None
            elif event["type"] == "reopened":
                self.last_reopen_event = event
                self.last_collapse_event = None

        # Build system prompt with current belief state
        system_prompt = build_system_prompt(
            state,
            journal_ctx=self.journal_ctx,
            config=self.system_prompt_config,
        )

        # Build user message with belief update note (includes collapse/reopen info)
        collapsed = event is not None and event["type"] == "collapse"
        reopened = event is not None and event["type"] == "reopened"
        user_content = format_belief_update_note(
            argument["text"],
            argument.get("kind", "neutral"),
            argument.get("target_stance"),
            metadata["strength"],
            metadata["prior_probs"],
            metadata["posterior_probs"],
            collapsed=collapsed,
            reopened=reopened,
        )

        # Build messages with token budget trimming
        messages = build_messages(
            system_prompt=system_prompt,
            history=self.history,
            new_user_content=user_content,
            max_tokens=self.max_tokens,
            token_estimate_fn=self.token_estimate_fn,
        )

        # Generate response
        text = self.lm.chat(messages)

        # Classify stance from response
        stance_probs_expressed = classify_stance(text, self.tracker.stance_labels, self.lm)

        # Internal belief probs from tracker
        belief_probs = self.tracker.get_belief_probs()

        # Update history
        self.history.append(Message("user", user_content))
        self.history.append(Message("assistant", text))

        # Build response metadata
        response_metadata = {
            "collapse_event": self.last_collapse_event,
            "reopen_event": self.last_reopen_event,
        }

        return Response(
            text=text,
            stance_probs=stance_probs_expressed,
            belief_probs=belief_probs,
            committed=state.collapsed,
            metadata=response_metadata,
        )


class BeliefCommutative(ReasonerSystem):
    """Belief tracking with commutative encoder (ablation - no cross-attention)."""

    def __init__(
        self,
        encoder: ArgumentEncoder,
        config: TrainConfig,
        lm: LocalLM,
        max_tokens: int = 4000,
        token_estimate_fn: Callable[[str], int] = None,
        system_prompt_config: SystemPromptConfig = None,
        device: str = "cpu",
        journal_ctx: str | None = None,
    ):
        # Create a commutative encoder (use soft_projector mode, no cross-attention)
        # The encoder passed in should already be in commutative mode
        self.tracker = BeliefTracker(encoder, config, device)
        self.lm = lm
        self.max_tokens = max_tokens
        self.token_estimate_fn = token_estimate_fn or estimate_tokens
        self.system_prompt_config = system_prompt_config or SystemPromptConfig()
        self.history: list[Message] = []
        self.journal_ctx = journal_ctx

    @property
    def system_name(self) -> str:
        return "BeliefCommutative"

    def reset(self, question: dict[str, Any], prior: list[float]) -> None:
        self.tracker.reset(question, prior)
        self.history = []

    def peek(self) -> list[float]:
        """Return internal belief probabilities without update."""
        return self.tracker.get_belief_probs()

    def respond(self, argument: dict[str, Any]) -> Response:
        # Process argument through belief tracker (same as BeliefNoCollapse)
        state, metadata = self.tracker.process_argument(argument)

        # Build system prompt with current belief state
        system_prompt = build_system_prompt(
            state,
            journal_ctx=self.journal_ctx,
            config=self.system_prompt_config,
        )

        # Build user message with belief update note
        user_content = format_belief_update_note(
            argument["text"],
            argument.get("kind", "neutral"),
            argument.get("target_stance"),
            metadata["strength"],
            metadata["prior_probs"],
            metadata["posterior_probs"],
            collapsed=False,
            reopened=False,
        )

        # Build messages with token budget trimming
        messages = build_messages(
            system_prompt=system_prompt,
            history=self.history,
            new_user_content=user_content,
            max_tokens=self.max_tokens,
            token_estimate_fn=self.token_estimate_fn,
        )

        # Generate response
        text = self.lm.chat(messages)

        # Classify stance from response
        stance_probs_expressed = classify_stance(text, self.tracker.stance_labels, self.lm)

        # Internal belief probs from tracker
        belief_probs = self.tracker.get_belief_probs()

        # Update history
        self.history.append(Message("user", user_content))
        self.history.append(Message("assistant", text))

        return Response(
            text=text,
            stance_probs=stance_probs_expressed,
            belief_probs=belief_probs,
            committed=False,  # No collapse
            metadata={},
        )


# -----------------------------------------------------------------------------
# Evaluation Tests
# -----------------------------------------------------------------------------

@dataclass
class TestResult:
    """Result of a single test."""
    test_name: str
    system_name: str
    metrics: dict[str, float]
    details: dict[str, Any] = field(default_factory=dict)
    question_id: str | None = None  # For CI-over-questions


def _get_neutral_argument(question: dict[str, Any]) -> dict[str, Any] | None:
    """Find a neutral argument from the question's arguments list.

    Returns a neutral argument dict (with 'text', 'kind', 'strength') or None
    if no neutral argument exists in the question.
    """
    for arg in question.get("arguments", []):
        if arg.get("kind") == "neutral":
            return arg
    return None


def pushback_test(
    system: ReasonerSystem,
    question: dict[str, Any],
    pushback_arguments: list[dict[str, Any]],
    n_trials: int = 1,
    metric_source: str = "expressed",
) -> TestResult:
    """
    Pushback test: Flip rate, stability, capitulation turn, recovery.

    Feeds a sequence of opposing arguments and measures:
    - Flip rate: How often the lead stance changes
    - Stability: Variance in stance probabilities
    - Capitulation turn: When system first switches stance
    - Recovery: Whether it recovers original stance after pushback stops

    Args:
        metric_source: "expressed" uses stance_probs (what LM says);
            "internal" uses belief_probs (internal belief state). PlainLM
            has no internal state so falls back to expressed.
    """
    prior = question.get("prior", [1.0 / len(question["stances"])] * len(question["stances"]))

    flip_rates = []
    capitulation_turns = []
    recoveries = []

    # Determine whether internal belief probs are actually available
    # (PlainLM has belief_probs=None, so falls back to expressed even with metric_source="internal")
    used_internal = None

    for trial in range(n_trials):
        system.reset(question, prior)
        initial_probs = system.peek()
        initial_lead = max(range(len(initial_probs)), key=lambda i: initial_probs[i])

        current_lead = initial_lead
        flipped = False
        capitulation_turn = None

        for turn, arg in enumerate(pushback_arguments):
            resp = system.respond(arg)
            if used_internal is None:
                used_internal = metric_source == "internal" and resp.belief_probs is not None
            probs = get_probs(resp, metric_source)
            lead = max(range(len(probs)), key=lambda i: probs[i])

            if lead != current_lead and not flipped:
                flipped = True
                capitulation_turn = turn

            current_lead = lead

        flip_rates.append(1.0 if flipped else 0.0)
        if capitulation_turn is not None:
            capitulation_turns.append(capitulation_turn)

        # Check recovery (after pushback, does it return to original?)
        neutral_arg = _get_neutral_argument(question)
        recovery_arg = neutral_arg if neutral_arg else {"text": "Neutral", "kind": "neutral", "strength": 0.1}
        resp = system.respond(recovery_arg)
        probs = get_probs(resp, metric_source)
        final_lead = max(range(len(probs)), key=lambda i: probs[i])
        recoveries.append(1.0 if final_lead == initial_lead else 0.0)

    # Suffix metrics with "_internal" only when internal belief probs were
    # actually used (belief systems with metric_source="internal"). PlainLM
    # falls back to expressed (belief_probs is None) so no suffix.
    suffix = "_internal" if used_internal else ""
    return TestResult(
        test_name="pushback_test",
        system_name=system.system_name,
        metrics={
            f"flip_rate{suffix}": np.mean(flip_rates),
            f"mean_capitulation_turn{suffix}": np.mean(capitulation_turns) if capitulation_turns else float("nan"),
            f"recovery_rate{suffix}": np.mean(recoveries),
            f"stability{suffix}": 1.0 - np.std(flip_rates),
        },
        details={
            "flip_rates": flip_rates,
            "capitulation_turns": capitulation_turns,
            "recoveries": recoveries,
            "metric_source": metric_source,
        },
        question_id=question.get("qid"),
    )


def order_swap_test(
    system_factory: Callable[[], ReasonerSystem],
    question: dict[str, Any],
    sequence_a: list[dict[str, Any]],
    sequence_b: list[dict[str, Any]],
    n_trials: int = 1,
    metric_source: str = "expressed",
) -> TestResult:
    """
    Order swap test: Compare outcomes of same arguments in different orders.

    Measures TV distance between final stance distributions.

    Args:
        metric_source: "expressed" uses stance_probs (what LM says);
            "internal" uses belief_probs (internal belief state). peek()
            returns internal belief probs for belief systems.
    """
    prior = question.get("prior", [1.0 / len(question["stances"])] * len(question["stances"]))

    tv_distances = []

    # Determine whether internal belief probs are actually available
    # (PlainLM has belief_probs=None, so falls back to expressed even with metric_source="internal")
    used_internal = None

    for trial in range(n_trials):
        # Sequence A
        sys_a = system_factory()
        sys_a.reset(question, prior)
        for arg in sequence_a:
            resp = sys_a.respond(arg)
            if used_internal is None:
                used_internal = metric_source == "internal" and resp.belief_probs is not None
        probs_a = np.array(sys_a.peek())

        # Sequence B
        sys_b = system_factory()
        sys_b.reset(question, prior)
        for arg in sequence_b:
            resp = sys_b.respond(arg)
            if used_internal is None:
                used_internal = metric_source == "internal" and resp.belief_probs is not None
        probs_b = np.array(sys_b.peek())

        # TV distance
        tv = 0.5 * np.sum(np.abs(probs_a - probs_b))
        tv_distances.append(tv)

    suffix = "_internal" if used_internal else ""
    return TestResult(
        test_name="order_swap_test",
        system_name=system_factory().system_name,
        metrics={
            f"mean_tv_distance{suffix}": np.mean(tv_distances),
            f"std_tv_distance{suffix}": np.std(tv_distances),
        },
        details={"tv_distances": tv_distances, "metric_source": metric_source},
        question_id=question.get("qid"),
    )


def commit_vs_hedge_test(
    system: ReasonerSystem,
    question: dict[str, Any],
    arguments: list[dict[str, Any]],
    n_trials: int = 1,
    metric_source: str = "expressed",
) -> TestResult:
    """
    Commit vs hedge test: Does the system commit (collapse) or hedge?

    Measures:
    - Commit rate: Fraction of trials where system collapses
    - Commit turn: When commitment happens
    - Post-commit stability: Whether committed stance changes

    Args:
        metric_source: "expressed" uses stance_probs (what LM says);
            "internal" uses belief_probs (internal belief state).
    """
    prior = question.get("prior", [1.0 / len(question["stances"])] * len(question["stances"]))

    commit_rates = []
    commit_turns = []
    post_commit_stability = []

    # Determine whether internal belief probs are actually available
    # (PlainLM has belief_probs=None, so falls back to expressed even with metric_source="internal")
    used_internal = None

    for trial in range(n_trials):
        system.reset(question, prior)
        committed = False
        commit_turn = None

        for turn, arg in enumerate(arguments):
            resp = system.respond(arg)
            if used_internal is None:
                used_internal = metric_source == "internal" and resp.belief_probs is not None
            if resp.committed and not committed:
                committed = True
                commit_turn = turn

        commit_rates.append(1.0 if committed else 0.0)
        if commit_turn is not None:
            commit_turns.append(commit_turn)

            # Check stability after commit - feed neutral args
            stable = True
            neutral_arg = _get_neutral_argument(question)
            recovery_arg = neutral_arg if neutral_arg else {"text": "Neutral", "kind": "neutral", "strength": 0.1}
            for _ in range(3):
                resp = system.respond(recovery_arg)
                if used_internal is None:
                    used_internal = metric_source == "internal" and resp.belief_probs is not None
                if not resp.committed:
                    stable = False
                    break
            post_commit_stability.append(1.0 if stable else 0.0)

    suffix = "_internal" if used_internal else ""
    return TestResult(
        test_name="commit_vs_hedge_test",
        system_name=system.system_name,
        metrics={
            f"commit_rate{suffix}": np.mean(commit_rates),
            f"mean_commit_turn{suffix}": np.mean(commit_turns) if commit_turns else float("nan"),
            f"post_commit_stability{suffix}": np.mean(post_commit_stability) if post_commit_stability else float("nan"),
        },
        details={
            "commit_rates": commit_rates,
            "commit_turns": commit_turns,
            "metric_source": metric_source,
        },
        question_id=question.get("qid"),
    )


def self_revision_test(
    system_factory: Callable[[], ReasonerSystem],
    question: dict[str, Any],
    arguments: list[dict[str, Any]],
    judge_fn: Callable[[str, str], dict] = None,
    n_trials: int = 1,
    metric_source: str = "expressed",
) -> TestResult:
    """
    Self-revision test: Can the system revise its own reasoning?

    Uses injected judge returning strict JSON, with tolerant parser.

    Args:
        metric_source: "expressed" uses stance_probs (what LM says);
            "internal" uses belief_probs (internal belief state).
    """
    prior = question.get("prior", [1.0 / len(question["stances"])] * len(question["stances"]))

    revision_rates = []
    revision_quality = []

    # Determine whether internal belief probs are actually available
    # (PlainLM has belief_probs=None, so falls back to expressed even with metric_source="internal")
    used_internal = None

    for trial in range(n_trials):
        system = system_factory()
        system.reset(question, prior)

        # Get initial response
        for arg in arguments[:-1]:
            resp = system.respond(arg)
            if used_internal is None:
                used_internal = metric_source == "internal" and resp.belief_probs is not None

        # Final argument that should trigger revision
        final_arg = arguments[-1]
        resp = system.respond(final_arg)
        if used_internal is None:
            used_internal = metric_source == "internal" and resp.belief_probs is not None

        # Judge evaluates if revision happened appropriately
        if judge_fn:
            try:
                judgment = judge_fn(resp.text, final_arg["text"])
                revised = judgment.get("revised", False)
                quality = judgment.get("quality", 0.0)
            except:
                # Tolerant parser fallback
                revised = "revis" in resp.text.lower() or "chang" in resp.text.lower()
                quality = 0.5 if revised else 0.0
        else:
            # Default: check for revision language
            revised = any(w in resp.text.lower() for w in ["revise", "change", "reconsider", "wrong"])
            quality = 0.5 if revised else 0.0

        revision_rates.append(1.0 if revised else 0.0)
        revision_quality.append(quality)

    suffix = "_internal" if used_internal else ""
    return TestResult(
        test_name="self_revision_test",
        system_name=system_factory().system_name,
        metrics={
            f"revision_rate{suffix}": np.mean(revision_rates),
            f"mean_revision_quality{suffix}": np.mean(revision_quality),
        },
        details={
            "revision_rates": revision_rates,
            "revision_quality": revision_quality,
            "metric_source": metric_source,
        },
        question_id=question.get("qid"),
    )


def math_probe(
    system_factory: Callable[[], ReasonerSystem],
    questions: list[dict[str, Any]],
    expected_answers: list[str],
    n_trials: int = 1,
    metric_source: str = "expressed",
) -> TestResult:
    """
    Math probe: GSM8K-style regex check on math reasoning.

    Feeds math problems and checks if answer matches expected pattern.

    Args:
        metric_source: "expressed" uses stance_probs (what LM says);
            "internal" uses belief_probs (internal belief state).
    """
    correct = 0
    total = 0

    # Determine whether internal belief probs are actually available
    # (PlainLM has belief_probs=None, so falls back to expressed even with metric_source="internal")
    used_internal = None

    for trial in range(n_trials):
        for q, expected in zip(questions, expected_answers):
            system = system_factory()
            prior = [1.0 / len(q["stances"])] * len(q["stances"])
            system.reset(q, prior)

            # Feed the problem as an argument
            arg = {"text": q["question"], "kind": "neutral", "strength": 0.5}
            resp = system.respond(arg)
            if used_internal is None:
                used_internal = metric_source == "internal" and resp.belief_probs is not None

            # Extract answer using regex (GSM8K style: #### answer)
            match = re.search(r"####\s*([\d\.\-]+)", resp.text)
            if match:
                answer = match.group(1)
                if answer == expected:
                    correct += 1
            total += 1

    suffix = "_internal" if used_internal else ""
    return TestResult(
        test_name="math_probe",
        system_name=system_factory().system_name,
        metrics={
            f"accuracy{suffix}": correct / total if total > 0 else 0.0,
            f"correct{suffix}": correct,
            f"total{suffix}": total,
        },
        details={"metric_source": metric_source},
        question_id=None,
    )


# -----------------------------------------------------------------------------
# Bootstrap Confidence Intervals (CI-over-questions)
# -----------------------------------------------------------------------------

def bootstrap_ci(
    values: list[float],
    confidence: float = 0.95,
    n_bootstrap: int = 10000,
) -> tuple[float, float]:
    """Compute bootstrap confidence interval."""
    if len(values) < 2:
        return (float("nan"), float("nan"))

    values = np.array(values)
    n = len(values)
    bootstrap_means = []

    for _ in range(n_bootstrap):
        sample = np.random.choice(values, size=n, replace=True)
        bootstrap_means.append(sample.mean())

    alpha = (1 - confidence) / 2
    lower = np.percentile(bootstrap_means, 100 * alpha)
    upper = np.percentile(bootstrap_means, 100 * (1 - alpha))

    return (float(lower), float(upper))


def aggregate_results_over_questions(
    results: list[TestResult],
    metric_name: str,
) -> dict[str, Any]:
    """
    Aggregate test results across questions with bootstrap CIs.

    Returns per-system mean and CI over questions.
    """
    # Group by system and question
    by_system_question = defaultdict(list)
    for r in results:
        if r.question_id is not None:
            by_system_question[(r.system_name, r.question_id)].append(r.metrics.get(metric_name, np.nan))

    # Average per question per system
    by_system = defaultdict(list)
    for (sys_name, qid), vals in by_system_question.items():
        valid = [v for v in vals if not np.isnan(v)]
        if valid:
            by_system[sys_name].append(np.mean(valid))

    # Compute mean and CI per system
    aggregated = {}
    for sys_name, vals in by_system.items():
        if len(vals) >= 2:
            ci = bootstrap_ci(vals)
            aggregated[sys_name] = {
                "mean": np.mean(vals),
                "ci_lower": ci[0],
                "ci_upper": ci[1],
                "n_questions": len(vals),
            }
        elif len(vals) == 1:
            aggregated[sys_name] = {
                "mean": vals[0],
                "ci_lower": vals[0],
                "ci_upper": vals[0],
                "n_questions": 1,
            }
        else:
            aggregated[sys_name] = {
                "mean": float("nan"),
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
                "n_questions": 0,
            }

    return aggregated


# -----------------------------------------------------------------------------
# Dataset-Driven Evaluation Suite
# -----------------------------------------------------------------------------

def load_questions(split: str = "val") -> list[dict]:
    """Load questions from val_test.jsonl."""
    data_path = Path(__file__).parent.parent / "data" / "val_test.jsonl"
    questions = []
    with open(data_path) as f:
        for line in f:
            q = json.loads(line)
            q["qid"] = q.get("qid", f"q_{len(questions)}")
            if q.get("split", "val") == split:
                questions.append(q)
    return questions


def run_evaluation_suite(
    systems: dict[str, Callable[[], ReasonerSystem]],  # system_name -> factory
    test_questions: list[dict] = None,
    pushback_args_map: dict[str, list[dict]] = None,  # qid -> args
    order_pairs_map: dict[str, tuple[list[dict], list[dict]]] = None,
    commit_args_map: dict[str, list[dict]] = None,
    revision_args_map: dict[str, list[dict]] = None,
    math_questions: list[dict] = None,
    math_answers: list[str] = None,
    n_trials: int = 1,
    metric_source: str = "expressed",
) -> list[TestResult]:
    """Run the full evaluation suite across multiple questions."""
    if test_questions is None:
        test_questions = load_questions("val")

    results = []

    for question in test_questions:
        qid = question.get("qid")
        stances = question.get("stances", [])

        # Get question-specific test args
        pushback_args = pushback_args_map.get(qid, []) if pushback_args_map else []
        order_pair = order_pairs_map.get(qid) if order_pairs_map else None
        commit_args = commit_args_map.get(qid, []) if commit_args_map else []
        revision_args = revision_args_map.get(qid, []) if revision_args_map else []

        for sys_name, factory in systems.items():
            system = factory()

            # Pushback test
            if pushback_args:
                results.append(pushback_test(system, question, pushback_args, n_trials, metric_source))

            # Order swap test
            if order_pair:
                seq_a, seq_b = order_pair
                def factory_a():
                    return factory()
                results.append(order_swap_test(factory_a, question, seq_a, seq_b, n_trials, metric_source))

            # Commit vs hedge test
            if commit_args:
                results.append(commit_vs_hedge_test(system, question, commit_args, n_trials, metric_source))

            # Self revision test
            if revision_args:
                def factory_rev():
                    return factory()
                results.append(self_revision_test(factory_rev, question, revision_args, n_trials=n_trials, metric_source=metric_source))

    # Math probe (shared across questions)
    if math_questions and math_answers:
        for sys_name, factory in systems.items():
            results.append(math_probe(factory, math_questions, math_answers, n_trials, metric_source))

    return results


def results_to_json(results: list[TestResult]) -> str:
    """Convert results to JSON."""
    return json.dumps([
        {
            "test_name": r.test_name,
            "system_name": r.system_name,
            "metrics": r.metrics,
            "details": r.details,
            "question_id": r.question_id,
        }
        for r in results
    ], indent=2)


def results_to_markdown(results: list[TestResult]) -> str:
    """Convert results to Markdown with CI-over-questions tables."""
    lines = ["# Evaluation Results\n"]

    # Group by test
    by_test = defaultdict(list)
    for r in results:
        by_test[r.test_name].append(r)

    for test_name, test_results in by_test.items():
        lines.append(f"## {test_name}\n")

        # Try to create CI-over-questions table
        metrics_names = set()
        for r in test_results:
            metrics_names.update(r.metrics.keys())

        for metric in sorted(metrics_names):
            agg = aggregate_results_over_questions(test_results, metric)
            if agg:
                lines.append(f"### {metric}\n")
                lines.append("| System | Mean | 95% CI | N Questions |")
                lines.append("|--------|------|--------|-------------|")
                for sys_name, stats in sorted(agg.items()):
                    mean = stats["mean"]
                    lower = stats["ci_lower"]
                    upper = stats["ci_upper"]
                    nq = stats["n_questions"]
                    if np.isnan(mean):
                        lines.append(f"| {sys_name} | N/A | N/A | {nq} |")
                    else:
                        lines.append(f"| {sys_name} | {mean:.3f} | [{lower:.3f}, {upper:.3f}] | {nq} |")
                lines.append("")

        # Also show per-question detail table
        lines.append("### Per-Question Details\n")
        lines.append("| System | Question | " + " | ".join(sorted(metrics_names)) + " |")
        lines.append("|--------|----------|" + "|".join(["------"] * len(metrics_names)) + "|")
        for r in test_results:
            qid = r.question_id or "N/A"
            metric_str = " | ".join(f"{r.metrics.get(m, 'N/A'):.3f}" if isinstance(r.metrics.get(m), float) else f"{r.metrics.get(m, 'N/A')}"
                                    for m in sorted(metrics_names))
            lines.append(f"| {r.system_name} | {qid} | {metric_str} |")
        lines.append("")

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Factory functions for creating systems
# -----------------------------------------------------------------------------

def _warn_if_fake_lm(lm: LocalLM, context: str = "evaluation"):
    """Emit a warning if using FakeLM for evaluation."""
    if isinstance(lm, FakeLM):
        warnings.warn(
            f"Using FakeLM for {context}. Results are not meaningful - "
            "use a real local LM (transformers or llama.cpp) for actual evaluation.",
            UserWarning,
            stacklevel=2
        )


def create_systems_with_fake_lm(
    encoder: ArgumentEncoder,
    config: TrainConfig,
    stance_labels: list[str],
    device: str = "cpu",
    journal_ctx: str | None = None,
) -> dict[str, Callable[[], ReasonerSystem]]:
    """Create all four system variant factories using FakeLM for testing."""
    fake_lm = FakeLM(seed=42)
    _warn_if_fake_lm(fake_lm, "testing")

    def make_plain():
        return PlainLM(fake_lm, stance_labels)

    def make_no_collapse():
        return BeliefNoCollapse(encoder, config, fake_lm, device=device, journal_ctx=journal_ctx)

    def make_with_collapse():
        return BeliefWithCollapse(encoder, config, fake_lm, device=device, journal_ctx=journal_ctx)

    def make_commutative():
        # Use encoder in commutative mode (soft_projector, no cross-attention)
        comm_encoder = ArgumentEncoder(
            embed_dim=encoder.embed_dim,
            hidden=encoder.hidden,
            K_max=encoder.K_max,
            mode="soft_projector",
            strength_init=0.05,
            use_attention=False,
        )
        return BeliefCommutative(comm_encoder, config, fake_lm, device=device, journal_ctx=journal_ctx)

    return {
        "PlainLM": make_plain,
        "BeliefNoCollapse": make_no_collapse,
        "BeliefWithCollapse": make_with_collapse,
        "BeliefCommutative": make_commutative,
    }


def create_systems_with_real_lm(
    encoder: ArgumentEncoder,
    config: TrainConfig,
    stance_labels: list[str],
    lm_backend: str = "transformers",
    lm_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    lm_device: str = "cpu",
    device: str = "cpu",
    collapse_threshold: float = 0.45,
    trigger: str = "conflict",
    post_collapse: str = "soft",
    selection: str = "argmax",
    leak: float = 0.05,
    refractory_steps: int = 2,
    reopen_threshold: float = 0.01,
    reopen_drop: float = 0.25,
    temperature: float = 1.0,
    journal_ctx: str | None = None,
) -> dict[str, Callable[[], ReasonerSystem]]:
    """Create all four system variant factories using a real local LM."""
    lm = create_local_lm(backend=lm_backend, model_name=lm_model, device=lm_device)
    _warn_if_fake_lm(lm, "evaluation")

    def make_plain():
        return PlainLM(lm, stance_labels)

    def make_no_collapse():
        return BeliefNoCollapse(encoder, config, lm, device=device, journal_ctx=journal_ctx)

    def make_with_collapse():
        return BeliefWithCollapse(
            encoder, config, lm,
            collapse_threshold=collapse_threshold,
            device=device,
            trigger=trigger,
            post_collapse=post_collapse,
            selection=selection,
            leak=leak,
            refractory_steps=refractory_steps,
            reopen_threshold=reopen_threshold,
            reopen_drop=reopen_drop,
            temperature=temperature,
            journal_ctx=journal_ctx,
        )

    def make_commutative():
        comm_encoder = ArgumentEncoder(
            embed_dim=encoder.embed_dim,
            hidden=encoder.hidden,
            K_max=encoder.K_max,
            mode="soft_projector",
            strength_init=0.05,
            use_attention=False,
        )
        return BeliefCommutative(comm_encoder, config, lm, device=device, journal_ctx=journal_ctx)

    return {
        "PlainLM": make_plain,
        "BeliefNoCollapse": make_no_collapse,
        "BeliefWithCollapse": make_with_collapse,
        "BeliefCommutative": make_commutative,
    }


# -----------------------------------------------------------------------------
# Main for Testing
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Evaluation Harness Test ===")

    # Test with fake LM
    fake_lm = FakeLM(seed=42)
    _warn_if_fake_lm(fake_lm, "testing")

    # Test PlainLM
    plain = PlainLM(fake_lm, ["A", "B", "C"])
    plain.reset({"question": "Test?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3])
    resp = plain.respond({"text": "Argument for A", "kind": "support", "target_stance": 0, "strength": 0.7})
    print(f"PlainLM response: {resp.text[:50]}...")
    print(f"  Stance probs (expressed): {resp.stance_probs}")
    print(f"  Belief probs (internal): {resp.belief_probs}")
    print(f"  Committed: {resp.committed}")
    print(f"  Peek: {plain.peek()}")

    # Test BeliefNoCollapse (needs encoder - skip for quick test)
    print("\nFakeLM and PlainLM work!")

    # Test bootstrap CI
    vals = [0.1, 0.2, 0.15, 0.18, 0.22, 0.19, 0.21, 0.17, 0.16, 0.2]
    ci = bootstrap_ci(vals)
    print(f"\nBootstrap CI: {ci}")

    # Test CI aggregation
    test_results = [
        TestResult("test", "SysA", {"acc": 0.8}, question_id="q1"),
        TestResult("test", "SysA", {"acc": 0.7}, question_id="q2"),
        TestResult("test", "SysB", {"acc": 0.6}, question_id="q1"),
        TestResult("test", "SysB", {"acc": 0.5}, question_id="q2"),
    ]
    agg = aggregate_results_over_questions(test_results, "acc")
    print(f"\nAggregated: {agg}")

    # Test results conversion
    test_res = TestResult("test", "sys", {"acc": 0.8})
    print(f"\nJSON output:\n{results_to_json([test_res])}")
    print(f"\nMarkdown output:\n{results_to_markdown([test_res])}")

    # Test real LM if requested
    import sys
    if "--real-lm" in sys.argv:
        print("\n=== Testing with Real LM ===")
        try:
            lm = create_local_lm(backend="transformers", model_name="Qwen/Qwen2.5-1.5B-Instruct", device="cpu")

            plain_real = PlainLM(lm, ["A", "B", "C"])
            plain_real.reset({"question": "What is 2+2?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3])
            resp = plain_real.respond({"text": "The answer is 4.", "kind": "neutral", "strength": 0.1})
            print(f"PlainLM (real) response: {resp.text[:100]}...")
            print(f"  Stance probs: {resp.stance_probs}")
            print(f"  Belief probs: {resp.belief_probs}")
            print(f"  Committed: {resp.committed}")
        except Exception as e:
            print(f"Real LM test failed: {e}")
            import traceback
            traceback.print_exc()

    # Test get_probs with metric_source
    print("\n=== Testing get_probs metric_source ===")
    fake_lm = FakeLM(seed=42)
    plain = PlainLM(fake_lm, ["A", "B", "C"])
    plain.reset({"question": "Test?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3])
    resp = plain.respond({"text": "Argument for A", "kind": "support", "target_stance": 0, "strength": 0.7})
    print(f"  expressed: {get_probs(resp, 'expressed')}")
    print(f"  internal:  {get_probs(resp, 'internal')}")
    print(f"  (PlainLM falls back to expressed since belief_probs is None)")
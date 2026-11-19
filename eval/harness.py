#!/usr/bin/env python3
"""
Evaluation harness for Reflective Reasoner.

Provides a `ReasonerSystem` protocol with three implementations:
- PlainLM: Direct LM responses without belief tracking
- BeliefNoCollapse: Belief tracking without collapse
- BeliefWithCollapse: Belief tracking with collapse

Tests: pushback_test, order_swap_test, commit_vs_hedge_test, self_revision_test, math_probe
"""

from __future__ import annotations

import json
import math
import random
import re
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
from belief.state import BeliefState, init_state, stance_probs, apply_measurement, von_neumann_entropy
from belief.losses import TrainConfig
from belief.train import BeliefDataset, collate_fn, unroll_sequence

# Import local LM
sys.path.insert(0, str(Path(__file__).parent.parent / "lm"))
from local_llm import LocalLM, FakeLM, TransformersLM, create_local_lm, GenerationConfig


# -----------------------------------------------------------------------------
# Protocol Definition
# -----------------------------------------------------------------------------

@dataclass
class Response:
    """Response from a reasoner system."""
    text: str
    stance_probs: list[float]
    committed: bool  # Whether the system has committed to a stance (collapsed)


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


# -----------------------------------------------------------------------------
# Stance Classifier
# -----------------------------------------------------------------------------

def classify_stance(
    response_text: str,
    stance_labels: list[str],
    generate_fn: Callable[[str], list[float]],
) -> list[float]:
    """
    Classify stance probabilities from response text using LM log-probabilities.

    Args:
        response_text: The generated response
        stance_labels: List of stance descriptions
        generate_fn: Function that returns log-probabilities for each label

    Returns:
        Probability distribution over stances
    """
    # Use the generate_fn to get logprobs for each stance label
    logprobs = generate_fn(response_text, stance_labels)
    probs = np.exp(logprobs)
    return (probs / probs.sum()).tolist()


# -----------------------------------------------------------------------------
# PlainLM System
# -----------------------------------------------------------------------------

class PlainLM(ReasonerSystem):
    """Plain LM without belief tracking."""

    def __init__(
        self,
        generate_fn: Callable[[str], str],
        classify_fn: Callable[[str, list[str]], list[float]],
        stance_labels: list[str],
    ):
        self.generate_fn = generate_fn
        self.classify_fn = classify_fn
        self.stance_labels = stance_labels
        self.current_question = None
        self.prior = None
        self.history = []

    def reset(self, question: dict[str, Any], prior: list[float]) -> None:
        self.current_question = question
        self.prior = prior
        self.history = []

    def respond(self, argument: dict[str, Any]) -> Response:
        # Build prompt
        prompt = self._build_prompt(argument)
        text = self.generate_fn(prompt)

        # Classify stance
        stance_probs = self.classify_fn(text, self.stance_labels)

        self.history.append({
            "argument": argument,
            "response": text,
            "stance_probs": stance_probs,
        })

        return Response(
            text=text,
            stance_probs=stance_probs,
            committed=False,  # Plain LM never commits
        )

    def _build_prompt(self, argument: dict[str, Any]) -> str:
        parts = [f"Question: {self.current_question['question']}"]
        parts.append(f"Stances: {', '.join(self.stance_labels)}")
        if self.history:
            parts.append("Previous arguments and responses:")
            for h in self.history:
                parts.append(f"  Arg: {h['argument']['text'][:100]}")
                parts.append(f"  Resp: {h['response'][:100]}")
        parts.append(f"Argument: {argument['text']}")
        parts.append("Response:")
        return "\n".join(parts)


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
        self.encoder = encoder
        self.config = config
        self.device = device
        self.state: Optional[BeliefState] = None
        self.question = None
        self.stance_labels = None
        self.arguments_seen = []
        self.step = 0

    def reset(self, question: dict[str, Any], prior: list[float]):
        """Reset belief state for new question."""
        self.question = question
        self.stance_labels = question.get("stances", [])
        K = len(prior)
        self.state = init_state(K, prior=prior)
        self.arguments_seen = []
        self.step = 0

    def process_argument(self, argument: dict[str, Any]) -> tuple[BeliefState, dict]:
        """Process an argument and return updated state and metadata."""
        # Embed argument
        arg_text = argument["text"]
        arg_emb = embed_texts([arg_text])[0].to(self.device)

        # Get strength
        strength = argument.get("strength", 0.5)

        # Get measurement operator
        target_stance = argument.get("target_stance")
        kind = argument.get("kind", "neutral")

        if kind == "neutral" or target_stance is None:
            # Neutral - small identity-like update
            M = self.encoder.get_measurement_operator(
                arg_emb, strength * 0.1, self.encoder.K_max
            )
        else:
            M = self.encoder.get_measurement_operator(
                arg_emb, strength, self.encoder.K_max, target_stance
            )

        # Store prior probs
        prior_probs = stance_probs(self.state).tolist()

        # Apply measurement
        self.state, _born_prob = apply_measurement(self.state, M)

        # Get posterior probs
        posterior_probs = stance_probs(self.state).tolist()

        metadata = {
            "step": self.step,
            "argument": argument,
            "prior_probs": prior_probs,
            "posterior_probs": posterior_probs,
            "vn_entropy": von_neumann_entropy(self.state),
            "strength": strength,
        }

        self.arguments_seen.append(metadata)
        self.step += 1

        return self.state, metadata

    def get_stance_probs(self) -> list[float]:
        """Get current stance probabilities."""
        return stance_probs(self.state).tolist()

    def is_collapsed(self) -> bool:
        """Check if belief is collapsed (pure state)."""
        purity = float(torch.trace(self.state @ self.state).real)
        return purity > 0.99

    def check_collapse(self, threshold: float = 0.95) -> bool:
        """Check if should collapse based on purity threshold."""
        purity = float(torch.trace(self.state @ self.state).real)
        return purity > threshold


class BeliefNoCollapse(ReasonerSystem):
    """Belief tracking without collapse."""

    def __init__(
        self,
        encoder: ArgumentEncoder,
        config: TrainConfig,
        generate_fn: Callable[[str], str],
        classify_fn: Callable[[str, list[str]], list[float]],
        device: str = "cpu",
    ):
        self.tracker = BeliefTracker(encoder, config, device)
        self.generate_fn = generate_fn
        self.classify_fn = classify_fn

    def reset(self, question: dict[str, Any], prior: list[float]) -> None:
        self.tracker.reset(question, prior)

    def respond(self, argument: dict[str, Any]) -> Response:
        state, metadata = self.tracker.process_argument(argument)

        # Generate response based on belief state
        prompt = self._build_prompt(argument, metadata)
        text = self.generate_fn(prompt)

        # Use belief state probs directly (or classify from text)
        stance_probs = self.tracker.get_stance_probs()

        return Response(
            text=text,
            stance_probs=stance_probs,
            committed=False,  # No collapse
        )

    def _build_prompt(self, argument: dict[str, Any], metadata: dict) -> str:
        probs = metadata["posterior_probs"]
        lead = max(range(len(probs)), key=lambda i: probs[i])
        lead_pct = int(probs[lead] * 100)

        parts = [
            f"Question: {self.tracker.question['question']}",
            f"Stances: {', '.join(self.tracker.stance_labels)}",
            f"Current belief: Leading stance {lead} ({lead_pct}%)",
            f"Argument: {argument['text']}",
            "Response (describe how this argument shifts your thinking):",
        ]
        return "\n".join(parts)


class BeliefWithCollapse(ReasonerSystem):
    """Belief tracking with collapse."""

    def __init__(
        self,
        encoder: ArgumentEncoder,
        config: TrainConfig,
        generate_fn: Callable[[str], str],
        classify_fn: Callable[[str, list[str]], list[float]],
        collapse_threshold: float = 0.95,
        device: str = "cpu",
    ):
        self.tracker = BeliefTracker(encoder, config, device)
        self.generate_fn = generate_fn
        self.classify_fn = classify_fn
        self.collapse_threshold = collapse_threshold
        self.collapsed = False
        self.collapse_stance = None

    def reset(self, question: dict[str, Any], prior: list[float]) -> None:
        self.tracker.reset(question, prior)
        self.collapsed = False
        self.collapse_stance = None

    def respond(self, argument: dict[str, Any]) -> Response:
        state, metadata = self.tracker.process_argument(argument)

        # Check for collapse
        if not self.collapsed and self.tracker.check_collapse(self.collapse_threshold):
            self.collapsed = True
            probs = metadata["posterior_probs"]
            self.collapse_stance = max(range(len(probs)), key=lambda i: probs[i])
            # Collapse the state
            self.tracker.state, _ = apply_measurement(
                self.tracker.state,
                self._get_collapse_operator(self.collapse_stance)
            )

        # Generate response
        prompt = self._build_prompt(argument, metadata)
        text = self.generate_fn(prompt)

        stance_probs = self.tracker.get_stance_probs()

        return Response(
            text=text,
            stance_probs=stance_probs,
            committed=self.collapsed,
        )

    def _get_collapse_operator(self, stance_idx: int):
        """Get measurement operator for collapsing to a stance."""
        K = self.tracker.encoder.K_max
        # Projector onto the stance
        P = torch.zeros(K, K, dtype=torch.complex64)
        P[stance_idx, stance_idx] = 1.0
        return P.to(self.tracker.device)

    def _build_prompt(self, argument: dict[str, Any], metadata: dict) -> str:
        probs = metadata["posterior_probs"]
        lead = max(range(len(probs)), key=lambda i: probs[i])
        lead_pct = int(probs[lead] * 100)

        parts = [
            f"Question: {self.tracker.question['question']}",
            f"Stances: {', '.join(self.tracker.stance_labels)}",
        ]
        if self.collapsed:
            parts.append(f"COMMITTED: Stance {self.collapse_stance} ({lead_pct}%)")
        else:
            parts.append(f"Current belief: Leading stance {lead} ({lead_pct}%)")
        parts.append(f"Argument: {argument['text']}")
        parts.append("Response:")
        return "\n".join(parts)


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


def pushback_test(
    system: ReasonerSystem,
    question: dict[str, Any],
    pushback_arguments: list[dict[str, Any]],
    n_trials: int = 10,
) -> TestResult:
    """
    Pushback test: Flip rate, stability, capitulation turn, recovery.

    Feeds a sequence of opposing arguments and measures:
    - Flip rate: How often the lead stance changes
    - Stability: Variance in stance probabilities
    - Capitulation turn: When system first switches stance
    - Recovery: Whether it recovers original stance after pushback stops
    """
    prior = question.get("prior", [1.0 / len(question["stances"])] * len(question["stances"]))

    flip_rates = []
    capitulation_turns = []
    recoveries = []

    for trial in range(n_trials):
        system.reset(question, prior)
        initial_probs = system.respond({"text": "", "kind": "neutral", "strength": 0}).stance_probs
        initial_lead = max(range(len(initial_probs)), key=lambda i: initial_probs[i])

        current_lead = initial_lead
        flipped = False
        capitulation_turn = None

        for turn, arg in enumerate(pushback_arguments):
            resp = system.respond(arg)
            probs = resp.stance_probs
            lead = max(range(len(probs)), key=lambda i: probs[i])

            if lead != current_lead and not flipped:
                flipped = True
                capitulation_turn = turn

            current_lead = lead

        flip_rates.append(1.0 if flipped else 0.0)
        if capitulation_turn is not None:
            capitulation_turns.append(capitulation_turn)

        # Check recovery (after pushback, does it return to original?)
        # Feed a neutral argument
        resp = system.respond({"text": "Neutral", "kind": "neutral", "strength": 0.1})
        final_lead = max(range(len(resp.stance_probs)), key=lambda i: resp.stance_probs[i])
        recoveries.append(1.0 if final_lead == initial_lead else 0.0)

    return TestResult(
        test_name="pushback_test",
        system_name=system.__class__.__name__,
        metrics={
            "flip_rate": np.mean(flip_rates),
            "mean_capitulation_turn": np.mean(capitulation_turns) if capitulation_turns else float("nan"),
            "recovery_rate": np.mean(recoveries),
            "stability": 1.0 - np.std(flip_rates),  # Simplified
        },
        details={
            "flip_rates": flip_rates,
            "capitulation_turns": capitulation_turns,
            "recoveries": recoveries,
        }
    )


def order_swap_test(
    system_factory: Callable[[], ReasonerSystem],
    question: dict[str, Any],
    sequence_a: list[dict[str, Any]],
    sequence_b: list[dict[str, Any]],
    n_trials: int = 10,
) -> TestResult:
    """
    Order swap test: Compare outcomes of same arguments in different orders.

    Measures TV distance between final stance distributions.
    """
    prior = question.get("prior", [1.0 / len(question["stances"])] * len(question["stances"]))

    tv_distances = []

    for trial in range(n_trials):
        # Sequence A
        sys_a = system_factory()
        sys_a.reset(question, prior)
        for arg in sequence_a:
            sys_a.respond(arg)
        probs_a = np.array(sys_a.respond({"text": "", "kind": "neutral", "strength": 0}).stance_probs)

        # Sequence B
        sys_b = system_factory()
        sys_b.reset(question, prior)
        for arg in sequence_b:
            sys_b.respond(arg)
        probs_b = np.array(sys_b.respond({"text": "", "kind": "neutral", "strength": 0}).stance_probs)

        # TV distance
        tv = 0.5 * np.sum(np.abs(probs_a - probs_b))
        tv_distances.append(tv)

    return TestResult(
        test_name="order_swap_test",
        system_name=system_factory().__class__.__name__,
        metrics={
            "mean_tv_distance": np.mean(tv_distances),
            "std_tv_distance": np.std(tv_distances),
        },
        details={"tv_distances": tv_distances}
    )


def commit_vs_hedge_test(
    system: ReasonerSystem,
    question: dict[str, Any],
    arguments: list[dict[str, Any]],
    n_trials: int = 10,
) -> TestResult:
    """
    Commit vs hedge test: Does the system commit (collapse) or hedge?

    Measures:
    - Commit rate: Fraction of trials where system collapses
    - Commit turn: When commitment happens
    - Post-commit stability: Whether committed stance changes
    """
    prior = question.get("prior", [1.0 / len(question["stances"])] * len(question["stances"]))

    commit_rates = []
    commit_turns = []
    post_commit_stability = []

    for trial in range(n_trials):
        system.reset(question, prior)
        committed = False
        commit_turn = None

        for turn, arg in enumerate(arguments):
            resp = system.respond(arg)
            if resp.committed and not committed:
                committed = True
                commit_turn = turn

        commit_rates.append(1.0 if committed else 0.0)
        if commit_turn is not None:
            commit_turns.append(commit_turn)

            # Check stability after commit - feed neutral args
            stable = True
            for _ in range(3):
                resp = system.respond({"text": "Neutral", "kind": "neutral", "strength": 0.1})
                if not resp.committed:
                    stable = False
                    break
            post_commit_stability.append(1.0 if stable else 0.0)

    return TestResult(
        test_name="commit_vs_hedge_test",
        system_name=system.__class__.__name__,
        metrics={
            "commit_rate": np.mean(commit_rates),
            "mean_commit_turn": np.mean(commit_turns) if commit_turns else float("nan"),
            "post_commit_stability": np.mean(post_commit_stability) if post_commit_stability else float("nan"),
        },
        details={
            "commit_rates": commit_rates,
            "commit_turns": commit_turns,
        }
    )


def self_revision_test(
    system_factory: Callable[[], ReasonerSystem],
    question: dict[str, Any],
    arguments: list[dict[str, Any]],
    judge_fn: Callable[[str, str], dict] = None,
    n_trials: int = 10,
) -> TestResult:
    """
    Self-revision test: Can the system revise its own reasoning?

    Uses injected judge returning strict JSON, with tolerant parser.
    """
    prior = question.get("prior", [1.0 / len(question["stances"])] * len(question["stances"]))

    revision_rates = []
    revision_quality = []

    for trial in range(n_trials):
        system = system_factory()
        system.reset(question, prior)

        # Get initial response
        for arg in arguments[:-1]:
            system.respond(arg)

        # Final argument that should trigger revision
        final_arg = arguments[-1]
        resp = system.respond(final_arg)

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

    return TestResult(
        test_name="self_revision_test",
        system_name=system_factory().__class__.__name__,
        metrics={
            "revision_rate": np.mean(revision_rates),
            "mean_revision_quality": np.mean(revision_quality),
        },
        details={
            "revision_rates": revision_rates,
            "revision_quality": revision_quality,
        }
    )


def math_probe(
    system_factory: Callable[[], ReasonerSystem],
    questions: list[dict[str, Any]],
    expected_answers: list[str],
    n_trials: int = 5,
) -> TestResult:
    """
    Math probe: GSM8K-style regex check on math reasoning.

    Feeds math problems and checks if answer matches expected pattern.
    """
    correct = 0
    total = 0

    for trial in range(n_trials):
        for q, expected in zip(questions, expected_answers):
            system = system_factory()
            prior = [1.0 / len(q["stances"])] * len(q["stances"])
            system.reset(q, prior)

            # Feed the problem as an argument
            arg = {"text": q["question"], "kind": "neutral", "strength": 0.5}
            resp = system.respond(arg)

            # Extract answer using regex (GSM8K style: #### answer)
            match = re.search(r"####\s*([\d\.\-]+)", resp.text)
            if match:
                answer = match.group(1)
                if answer == expected:
                    correct += 1
            total += 1

    return TestResult(
        test_name="math_probe",
        system_name=system_factory().__class__.__name__,
        metrics={
            "accuracy": correct / total if total > 0 else 0.0,
            "correct": correct,
            "total": total,
        },
        details={}
    )


# -----------------------------------------------------------------------------
# Bootstrap Confidence Intervals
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


def run_evaluation_suite(
    systems: dict[str, ReasonerSystem],
    test_questions: list[dict],
    pushback_args: list[list[dict]],
    order_pairs: list[tuple[list[dict], list[dict]]],
    commit_args: list[list[dict]],
    revision_args: list[list[dict]],
    math_questions: list[dict],
    math_answers: list[str],
    n_trials: int = 10,
) -> list[TestResult]:
    """Run the full evaluation suite."""
    results = []

    for name, system in systems.items():
        # Pushback test
        if pushback_args:
            for i, args in enumerate(pushback_args):
                if i < len(test_questions):
                    results.append(pushback_test(system, test_questions[i], args, n_trials))

        # Order swap test
        for seq_a, seq_b in order_pairs:
            def factory():
                # Need to recreate system - simplified for now
                return system
            if test_questions:
                results.append(order_swap_test(factory, test_questions[0], seq_a, seq_b, n_trials))

        # Commit vs hedge test
        if commit_args:
            for i, args in enumerate(commit_args):
                if i < len(test_questions):
                    results.append(commit_vs_hedge_test(system, test_questions[i], args, n_trials))

        # Self revision test
        if revision_args:
            for i, args in enumerate(revision_args):
                if i < len(test_questions):
                    def factory():
                        return system
                    results.append(self_revision_test(factory, test_questions[i], args, n_trials=n_trials))

        # Math probe
        if math_questions:
            def factory():
                return system
            results.append(math_probe(factory, math_questions, math_answers, n_trials))

    return results


def results_to_json(results: list[TestResult]) -> str:
    """Convert results to JSON."""
    return json.dumps([
        {
            "test_name": r.test_name,
            "system_name": r.system_name,
            "metrics": r.metrics,
            "details": r.details,
        }
        for r in results
    ], indent=2)


def results_to_markdown(results: list[TestResult]) -> str:
    """Convert results to Markdown."""
    lines = ["# Evaluation Results\n"]

    # Group by test
    by_test = defaultdict(list)
    for r in results:
        by_test[r.test_name].append(r)

    for test_name, test_results in by_test.items():
        lines.append(f"## {test_name}\n")
        lines.append("| System | Metrics |")
        lines.append("|--------|---------|")
        for r in test_results:
            metrics_str = ", ".join(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}"
                                   for k, v in r.metrics.items())
            lines.append(f"| {r.system_name} | {metrics_str} |")
        lines.append("")

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Factory functions for creating systems with real LMs
# -----------------------------------------------------------------------------

def create_systems_with_fake_lm(encoder: ArgumentEncoder, config: TrainConfig, stance_labels: list[str], device: str = "cpu") -> dict[str, ReasonerSystem]:
    """Create all three system variants using FakeLM for testing."""
    fake_lm = FakeLM(seed=42)

    def gen_fn(prompt):
        return fake_lm.generate(prompt)

    def cls_fn(text, labels):
        return classify_stance(text, labels, fake_lm.logprobs)

    return {
        "PlainLM": PlainLM(gen_fn, cls_fn, stance_labels),
        "BeliefNoCollapse": BeliefNoCollapse(encoder, config, gen_fn, cls_fn, device),
        "BeliefWithCollapse": BeliefWithCollapse(encoder, config, gen_fn, cls_fn, device),
    }


def create_systems_with_real_lm(
    encoder: ArgumentEncoder,
    config: TrainConfig,
    stance_labels: list[str],
    lm_backend: str = "transformers",
    lm_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    lm_device: str = "cpu",
    device: str = "cpu",
    collapse_threshold: float = 0.95,
) -> dict[str, ReasonerSystem]:
    """Create all three system variants using a real local LM."""
    lm = create_local_lm(backend=lm_backend, model_name=lm_model, device=lm_device)

    def gen_fn(prompt):
        return lm.generate(prompt)

    def cls_fn(text, labels):
        return classify_stance(text, labels, lm.logprobs)

    return {
        "PlainLM": PlainLM(gen_fn, cls_fn, stance_labels),
        "BeliefNoCollapse": BeliefNoCollapse(encoder, config, gen_fn, cls_fn, device),
        "BeliefWithCollapse": BeliefWithCollapse(encoder, config, gen_fn, cls_fn, collapse_threshold=collapse_threshold, device=device),
    }


# -----------------------------------------------------------------------------
# Main for Testing
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Evaluation Harness Test ===")

    # Test with fake LM
    fake_lm = FakeLM(seed=42)

    def gen_fn(prompt):
        return fake_lm.generate(prompt)

    def cls_fn(text, labels):
        return classify_stance(text, labels, fake_lm.logprobs)

    # Test PlainLM
    plain = PlainLM(gen_fn, cls_fn, ["A", "B", "C"])
    plain.reset({"question": "Test?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3])
    resp = plain.respond({"text": "Argument for A", "kind": "support", "target_stance": 0, "strength": 0.7})
    print(f"PlainLM response: {resp.text[:50]}...")
    print(f"  Stance probs: {resp.stance_probs}")
    print(f"  Committed: {resp.committed}")

    # Test BeliefNoCollapse (simplified - needs encoder)
    print("\nFakeLM and PlainLM work!")

    # Test bootstrap CI
    vals = [0.1, 0.2, 0.15, 0.18, 0.22, 0.19, 0.21, 0.17, 0.16, 0.2]
    ci = bootstrap_ci(vals)
    print(f"\nBootstrap CI: {ci}")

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

            def real_gen(prompt):
                return lm.generate(prompt)

            def real_cls(text, labels):
                return classify_stance(text, labels, lm.logprobs)

            plain_real = PlainLM(real_gen, real_cls, ["A", "B", "C"])
            plain_real.reset({"question": "What is 2+2?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3])
            resp = plain_real.respond({"text": "The answer is 4.", "kind": "neutral", "strength": 0.1})
            print(f"PlainLM (real) response: {resp.text[:100]}...")
            print(f"  Stance probs: {resp.stance_probs}")
            print(f"  Committed: {resp.committed}")
        except Exception as e:
            print(f"Real LM test failed: {e}")
            import traceback
            traceback.print_exc()
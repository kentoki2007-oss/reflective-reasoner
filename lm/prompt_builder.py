#!/usr/bin/env python3
"""
Prompt builder for Reflective Reasoner.

Provides utilities for:
- Describing belief states in natural language
- Building system prompts with journal context
- Constructing message histories with token-budget trimming
- Formatting belief update notes
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


# -----------------------------------------------------------------------------
# Entropy bins for natural language uncertainty descriptions
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class EntropyBin:
    """Bin for normalized Shannon entropy with natural language description."""
    max_entropy: float
    label: str
    # Probability of lead stance for this bin (approximate)
    lead_prob_range: tuple[float, float]


ENTROPY_BINS = [
    EntropyBin(0.10, "very certain", (0.85, 1.00)),
    EntropyBin(0.30, "fairly confident", (0.65, 0.85)),
    EntropyBin(0.50, "somewhat uncertain", (0.45, 0.65)),
    EntropyBin(0.70, "uncertain", (0.30, 0.45)),
    EntropyBin(1.00, "very uncertain", (0.00, 0.30)),
]


def _entropy_to_bin(norm_shannon: float) -> EntropyBin:
    """Map normalized Shannon entropy to a bin."""
    for bin_ in ENTROPY_BINS:
        if norm_shannon <= bin_.max_entropy:
            return bin_
    return ENTROPY_BINS[-1]


def _round_to_5pct(value: float) -> int:
    """Round probability to nearest 5%."""
    return int(round(value * 20)) * 5


# -----------------------------------------------------------------------------
# Belief State Description
# -----------------------------------------------------------------------------

def describe_belief(state: Any, style: str = "natural") -> str:
    """
    Describe a belief state in natural language or debug format.

    Args:
        state: BeliefState object with stance_probs, history, etc.
        style: "natural" for human-readable, "debug" for technical details

    Returns:
        Description string
    """
    # Get stance probabilities
    probs = state.stance_probs()
    if probs is None or len(probs) == 0:
        return "No stance probabilities available."

    # Find lead stance
    lead_idx = int(probs.argmax())
    lead_prob = float(probs[lead_idx])

    # Calculate normalized Shannon entropy
    # Avoid log(0) by adding small epsilon
    eps = 1e-10
    probs_clipped = probs + eps
    probs_clipped = probs_clipped / probs_clipped.sum()
    shannon = -float((probs_clipped * probs_clipped.log()).sum())
    max_entropy = math.log(len(probs))
    norm_shannon = shannon / max_entropy if max_entropy > 0 else 0.0

    # Get entropy bin
    bin_ = _entropy_to_bin(norm_shannon)

    # Check history for collapse/reopen events
    history = getattr(state, 'history', None)
    collapsed = False
    reopened = False
    if history and len(history) > 0:
        last_event = history[-1]
        if isinstance(last_event, dict):
            collapsed = last_event.get('event') == 'collapse'
            reopened = last_event.get('event') == 'reopen'

    if style == "natural":
        parts = []

        # Lead stance with rounded probability
        lead_pct = _round_to_5pct(lead_prob)
        parts.append(f"Leaning toward stance {lead_idx} ({lead_pct}%)")

        # Uncertainty wording from entropy bin
        parts.append(f"{bin_.label}")

        # Collapsed/reopened wording
        if collapsed:
            parts.append("(collapsed)")
        elif reopened:
            parts.append("(reopened after collapse)")

        return ". ".join(parts) + "."

    else:  # debug style
        stance_str = ", ".join(f"stance {i}: {_round_to_5pct(float(p))}%" for i, p in enumerate(probs))
        lines = [
            f"Stances: [{stance_str}]",
            f"Lead: stance {lead_idx} ({lead_prob:.4f})",
            f"Shannon entropy: {shannon:.4f} (norm: {norm_shannon:.4f})",
            f"Entropy bin: {bin_.label}",
        ]
        if collapsed:
            lines.append("Status: COLLAPSED")
        elif reopened:
            lines.append("Status: REOPENED")
        # Always show history length
        hist_len = len(history) if history else 0
        lines.append(f"History length: {hist_len}")
        return "\n".join(lines)


# -----------------------------------------------------------------------------
# System Prompt Building
# -----------------------------------------------------------------------------

DEFAULT_PERSONA = """You are a thoughtful reasoner who updates beliefs based on arguments.
You consider each argument carefully and explain how it shifts your thinking.
You are honest about uncertainty and willing to change your mind when evidence warrants it."""

DEFAULT_RULES = """Rules:
1. After each argument, you will be shown your updated belief state.
2. Describe how the argument affected your thinking in 2-3 sentences.
3. Never use physics jargon (superposition, collapse, measurement) in natural mode.
4. Express probabilities as rough percentages (e.g., "about 70%") not decimals.
5. If you collapse, acknowledge the commitment and note what would change your mind.
6. If you reopen, explain what new consideration prompted it."""


@dataclass
class SystemPromptConfig:
    """Configuration for system prompt building."""
    persona: str = DEFAULT_PERSONA
    rules: str = DEFAULT_RULES
    include_journal: bool = True


def build_system_prompt(
    state: Any,
    journal_ctx: str | None = None,
    persona: str | None = None,
    rules: str | None = None,
    config: SystemPromptConfig | None = None,
) -> str:
    """
    Build a system prompt for the reasoner.

    Args:
        state: Current belief state
        journal_ctx: Optional journal context string
        persona: Optional custom persona (overrides config)
        rules: Optional custom rules (overrides config)
        config: Optional SystemPromptConfig

    Returns:
        Complete system prompt string
    """
    if config is None:
        config = SystemPromptConfig()

    effective_persona = persona or config.persona
    effective_rules = rules or config.rules

    parts = [effective_persona]

    # Add current belief state
    belief_desc = describe_belief(state, style="natural")
    parts.append(f"\nCurrent belief: {belief_desc}")

    # Add journal context if available and enabled
    if config.include_journal and journal_ctx:
        parts.append(f"\nJournal context:\n{journal_ctx}")

    parts.append(f"\n{effective_rules}")

    return "\n".join(parts)


# -----------------------------------------------------------------------------
# Message Building with Token Budget
# -----------------------------------------------------------------------------

@dataclass
class Message:
    """A single message in a conversation."""
    role: str  # "system", "user", "assistant"
    content: str


def build_messages(
    system_prompt: str,
    history: list[Message],
    new_user_content: str,
    max_tokens: int = 4000,
    token_estimate_fn: callable = None,
) -> list[Message]:
    """
    Build message list with token-budget trimming.

    Never drops the system prompt. Trims oldest user/assistant pairs first.

    Args:
        system_prompt: System prompt (always included)
        history: Previous messages (excluding system)
        new_user_content: New user message to append
        max_tokens: Maximum token budget
        token_estimate_fn: Function to estimate tokens from string (default: len/4)

    Returns:
        List of messages including system prompt, trimmed history, and new user message
    """
    if token_estimate_fn is None:
        token_estimate_fn = lambda s: len(s) // 4  # Rough estimate: 4 chars per token

    # Estimate tokens
    system_tokens = token_estimate_fn(system_prompt)
    new_user_tokens = token_estimate_fn(new_user_content)

    # Start with system + new user
    messages = [
        Message("system", system_prompt),
        Message("user", new_user_content),
    ]
    used_tokens = system_tokens + new_user_tokens

    # Add history from most recent backwards
    # We add in reverse order (newest first) then reverse at the end
    kept_history = []
    for msg in reversed(history):
        msg_tokens = token_estimate_fn(msg.content)
        if used_tokens + msg_tokens <= max_tokens:
            kept_history.insert(0, msg)  # Prepend to maintain order
            used_tokens += msg_tokens
        else:
            break

    # Reconstruct: system + kept_history + new_user
    final_messages = [Message("system", system_prompt)]
    final_messages.extend(kept_history)
    final_messages.append(Message("user", new_user_content))

    return final_messages


# -----------------------------------------------------------------------------
# Belief Update Note Formatting
# -----------------------------------------------------------------------------

def format_belief_update_note(
    argument_text: str,
    argument_kind: str,
    target_stance: int | None,
    strength: float,
    prior_probs: list[float],
    posterior_probs: list[float],
    collapsed: bool = False,
    reopened: bool = False,
) -> str:
    """
    Format a note describing how an argument updated the belief state.

    Args:
        argument_text: The argument that was presented
        argument_kind: "support", "oppose", or "neutral"
        target_stance: Target stance index (or None for neutral)
        strength: Argument strength [0, 1]
        prior_probs: Belief probabilities before argument
        posterior_probs: Belief probabilities after argument
        collapsed: Whether a collapse occurred
        reopened: Whether a reopen occurred

    Returns:
        Formatted note string
    """
    lines = []

    # Argument summary
    kind_str = {"support": "supporting", "oppose": "opposing", "neutral": "neutral about"}.get(
        argument_kind, argument_kind
    )
    if target_stance is not None:
        lines.append(f"Argument ({kind_str} stance {target_stance}, strength {strength:.1f}): {argument_text}")
    else:
        lines.append(f"Argument (neutral, strength {strength:.1f}): {argument_text}")

    # Belief shift
    prior_lead = int(max(range(len(prior_probs)), key=lambda i: prior_probs[i]))
    post_lead = int(max(range(len(posterior_probs)), key=lambda i: posterior_probs[i]))
    prior_lead_pct = _round_to_5pct(prior_probs[prior_lead])
    post_lead_pct = _round_to_5pct(posterior_probs[post_lead])

    if prior_lead != post_lead:
        lines.append(f"Lead stance shifted from {prior_lead} ({prior_lead_pct}%) to {post_lead} ({post_lead_pct}%)")
    else:
        shift = posterior_probs[post_lead] - prior_probs[prior_lead]
        direction = "increased" if shift > 0 else "decreased"
        lines.append(f"Confidence in stance {post_lead} {direction} from {prior_lead_pct}% to {post_lead_pct}%")

    # Collapse/reopen
    if collapsed:
        lines.append("→ BELIEF COLLAPSED: Committed to this stance.")
    elif reopened:
        lines.append("→ BELIEF REOPENED: New evidence prompted reconsideration.")

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Utility: Token estimation
# -----------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Rough token estimation (4 chars per token)."""
    return len(text) // 4


# -----------------------------------------------------------------------------
# Main for testing
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # Simple test with mock state
    class MockState:
        def __init__(self, probs, history=None):
            self._probs = probs
            self.history = history or []

        def stance_probs(self):
            import torch
            return torch.tensor(self._probs)

    # Test natural description
    state1 = MockState([0.7, 0.2, 0.1])
    print("=== Natural description (confident) ===")
    print(describe_belief(state1, "natural"))

    state2 = MockState([0.35, 0.35, 0.3], history=[{"event": "collapse"}])
    print("\n=== Natural description (collapsed) ===")
    print(describe_belief(state2, "natural"))

    state3 = MockState([0.34, 0.33, 0.33], history=[{"event": "reopen"}])
    print("\n=== Natural description (reopened) ===")
    print(describe_belief(state3, "natural"))

    state4 = MockState([0.4, 0.35, 0.25])
    print("\n=== Debug description ===")
    print(describe_belief(state4, "debug"))

    # Test system prompt
    print("\n=== System prompt ===")
    prompt = build_system_prompt(state1, journal_ctx="Previous session: debated existence of free will.")
    print(prompt[:500] + "...")

    # Test message building
    print("\n=== Message building ===")
    history = [
        Message("user", "Argument 1"),
        Message("assistant", "Response 1"),
        Message("user", "Argument 2"),
        Message("assistant", "Response 2"),
    ]
    messages = build_messages("System prompt", history, "New argument", max_tokens=100)
    print(f"Messages kept: {len(messages)} (system + {len(messages)-2} history + user)")

    # Test belief update note
    print("\n=== Belief update note ===")
    note = format_belief_update_note(
        "Mathematical truths exist necessarily",
        "support", 1, 0.6,
        [0.3, 0.3, 0.4],
        [0.2, 0.5, 0.3],
        collapsed=True,
    )
    print(note)
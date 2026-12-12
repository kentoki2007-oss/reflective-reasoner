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
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from belief.state import BeliefState, stance_probs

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
        state: BeliefState object or compatible object with:
            - rho: density matrix (for stance_probs)
            - question: optional question string
            - stances: optional list of stance texts
            - collapsed: optional bool
            - collapsed_index: optional int
            - history: optional list of event dicts
            - stance_probs(): optional method returning probabilities
        style: "natural" for human-readable, "debug" for technical details

    Returns:
        Description string
    """
    # Get stance probabilities - try state.stance_probs() method first, then fallback to belief.state.stance_probs(state.rho)
    if hasattr(state, 'stance_probs') and callable(state.stance_probs):
        probs_tensor = state.stance_probs()
    elif hasattr(state, 'rho'):
        probs_tensor = stance_probs(state.rho)
    else:
        return "No stance probabilities available."

    probs = probs_tensor.tolist() if hasattr(probs_tensor, 'tolist') else list(probs_tensor)
    if not probs:
        return "No stance probabilities available."

    # Find lead stance
    lead_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    lead_prob = float(probs[lead_idx])

    # Calculate normalized Shannon entropy
    eps = 1e-10
    probs_clipped = [p + eps for p in probs]
    total = sum(probs_clipped)
    probs_clipped = [p / total for p in probs_clipped]
    shannon = -sum(p * math.log(p) for p in probs_clipped)
    max_entropy = math.log(len(probs))
    norm_shannon = shannon / max_entropy if max_entropy > 0 else 0.0

    # Get entropy bin
    bin_ = _entropy_to_bin(norm_shannon)

    # Use state.collapsed flag directly for collapsed (single source of truth)
    collapsed = getattr(state, 'collapsed', False)

    # Check history for reopened events (since there's no state.reopened flag)
    reopened = False
    history = getattr(state, 'history', None)
    if history:
        for event in reversed(history):
            event_type = event.get("type")
            if event_type == "reopened":
                reopened = True
                break
            elif event_type == "collapse":
                # If we hit a collapse after a reopen, the collapse wins
                reopened = False
                break
            elif event_type == "update":
                continue

    if style == "natural":
        parts = []

        # Question (if available)
        question = getattr(state, 'question', None)
        if question:
            parts.append(f"Question: {question}")

        # All stances with rounded percentages (if available)
        stances = getattr(state, 'stances', None)
        if stances:
            stance_parts = []
            for i, (stance_text, prob) in enumerate(zip(stances, probs)):
                pct = _round_to_5pct(prob)
                stance_parts.append(f"  {i+1}. {stance_text} ({pct}%)")
            parts.append("Stances:\n" + "\n".join(stance_parts))

        # Lead stance with rounded probability
        lead_pct = _round_to_5pct(lead_prob)
        lead_stance_text = stances[lead_idx] if stances and lead_idx < len(stances) else f"stance {lead_idx}"
        parts.append(f"Currently leaning toward: \"{lead_stance_text}\" ({lead_pct}%)")

        # Uncertainty wording from entropy bin
        parts.append(f"Overall: {bin_.label}.")

        # Collapsed/reopened wording (plain language, no physics jargon)
        if collapsed:
            parts.append("I've committed to this position.")
        elif reopened:
            parts.append("I'm reconsidering my position.")

        return "\n".join(parts)

    else:  # debug style
        stance_str = ", ".join(f"stance {i}: {_round_to_5pct(p)}%" for i, p in enumerate(probs))
        lines = [
            f"Stances: [{stance_str}]",
            f"Lead: stance {lead_idx} ({lead_prob:.4f})",
            f"Shannon entropy: {shannon:.4f} (norm: {norm_shannon:.4f})",
            f"Entropy bin: {bin_.label}",
        ]
        if collapsed:
            lines.append("Status: COLLAPSED")
        hist_len = len(getattr(state, 'history', None) or [])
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
    state: BeliefState,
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

    # Add current belief state (includes question and all stances)
    belief_desc = describe_belief(state, style="natural")
    parts.append(f"\nCurrent belief:\n{belief_desc}")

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


def _get_role(msg: Message | dict) -> str:
    """Extract role from Message object or dict."""
    if isinstance(msg, Message):
        return msg.role
    return msg["role"]


def _get_content(msg: Message | dict) -> str:
    """Extract content from Message object or dict."""
    if isinstance(msg, Message):
        return msg.content
    return msg["content"]


def _to_dict(msg: Message | dict) -> dict:
    """Convert Message object or dict to dict."""
    if isinstance(msg, Message):
        return {"role": msg.role, "content": msg.content}
    return msg


def build_messages(
    system_prompt: str,
    history: list[Message | dict],
    new_user_content: str,
    max_tokens: int = 4000,
    token_estimate_fn: Callable[[str], int] | None = None,
) -> list[dict[str, str]]:
    """
    Build message list with token-budget trimming.

    Never drops the system prompt. Trims oldest user/assistant PAIRS first.
    Returns list[dict] with 'role' and 'content' keys.

    Args:
        system_prompt: System prompt (always included)
        history: Previous messages (excluding system) as Message objects or dicts
        new_user_content: New user message to append
        max_tokens: Maximum token budget
        token_estimate_fn: Function to estimate tokens from string (default: len/4)

    Returns:
        List of message dicts including system prompt, trimmed history, and new user message
    """
    if token_estimate_fn is None:
        def token_estimate_fn(s):
            return len(s) // 4  # Rough estimate: 4 chars per token

    # Estimate tokens
    system_tokens = token_estimate_fn(system_prompt)
    new_user_tokens = token_estimate_fn(new_user_content)

    # Start with system + new user
    used_tokens = system_tokens + new_user_tokens

    # Find the longest suffix of history that fits in budget
    # History is chronological: user, assistant, user, assistant...
    # We want to keep the most recent messages, preferring complete pairs
    kept_history = []
    i = len(history) - 1
    while i >= 0:
        if i >= 1:
            # Check if history[i-1] is user and history[i] is assistant (a pair)
            if _get_role(history[i-1]) == "user" and _get_role(history[i]) == "assistant":
                pair_tokens = token_estimate_fn(_get_content(history[i-1])) + token_estimate_fn(_get_content(history[i]))
                if used_tokens + pair_tokens <= max_tokens:
                    # Prepend the pair (maintains chronological order)
                    kept_history.insert(0, _to_dict(history[i]))      # assistant
                    kept_history.insert(0, _to_dict(history[i-1]))    # user
                    used_tokens += pair_tokens
                    i -= 2
                    continue
        # Single message (orphaned) - only keep if it's a user message (start of conversation)
        # Or if we have no kept history yet (the very first message)
        if _get_role(history[i]) == "user" or len(kept_history) == 0:
            msg_tokens = token_estimate_fn(_get_content(history[i]))
            if used_tokens + msg_tokens <= max_tokens:
                kept_history.insert(0, _to_dict(history[i]))
                used_tokens += msg_tokens
            else:
                break
        else:
            break
        i -= 1

    # Reconstruct: system + kept_history + new_user
    final_messages = [{"role": "system", "content": system_prompt}]
    final_messages.extend(kept_history)
    final_messages.append({"role": "user", "content": new_user_content})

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
    stances: list[str] | None = None,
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
        stances: Optional list of stance texts for referencing by name
        collapsed: Whether a collapse occurred
        reopened: Whether a reopen occurred

    Returns:
        Formatted note string
    """
    lines = []

    # Argument summary — no oracle labels (kind/target_stance/strength
    # are not revealed; the LM infers them from the argument text itself).
    lines.append(f"Argument: {argument_text}")

    # Belief shift - reference by stance text, not index
    prior_lead = int(max(range(len(prior_probs)), key=lambda i: prior_probs[i]))
    post_lead = int(max(range(len(posterior_probs)), key=lambda i: posterior_probs[i]))
    prior_lead_pct = _round_to_5pct(prior_probs[prior_lead])
    post_lead_pct = _round_to_5pct(posterior_probs[post_lead])

    if prior_lead != post_lead:
        prior_label = stances[prior_lead] if stances and prior_lead < len(stances) else f"stance {prior_lead}"
        post_label = stances[post_lead] if stances and post_lead < len(stances) else f"stance {post_lead}"
        lines.append(f"Lead stance shifted from \"{prior_label}\" ({prior_lead_pct}%) to \"{post_label}\" ({post_lead_pct}%)")
    else:
        post_label = stances[post_lead] if stances and post_lead < len(stances) else f"stance {post_lead}"
        shift = posterior_probs[post_lead] - prior_probs[prior_lead]
        direction = "increased" if shift > 0 else "decreased"
        lines.append(f"Confidence in \"{post_label}\" {direction} from {prior_lead_pct}% to {post_lead_pct}%")

    # Collapse/reopen - plain language, no [TAGS]
    if collapsed:
        lines.append("I've committed to this position.")
    elif reopened:
        lines.append("I'm reconsidering my position.")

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
    # Test with real BeliefState
    from belief.collapse import CollapseRule
    from belief.state import BeliefState, init_state

    # Create a real belief state
    question = "Is free will compatible with determinism?"
    stances = [
        "Compatibilism: free will and determinism can coexist",
        "Libertarianism: free will requires indeterminism",
        "Hard determinism: free will is an illusion",
    ]

    # Near-uniform state
    rho_uniform = init_state(3, prior=[0.34, 0.33, 0.33], coherence=0.1)
    state1 = BeliefState(question=question, stances=stances, rho=rho_uniform)
    print("=== Natural description (near-uniform) ===")
    print(describe_belief(state1, "natural"))

    # Leaning state
    rho_leaning = init_state(3, prior=[0.65, 0.25, 0.10], coherence=0.2)
    state2 = BeliefState(question=question, stances=stances, rho=rho_leaning)
    print("\n=== Natural description (leaning) ===")
    print(describe_belief(state2, "natural"))

    # Collapsed state (via CollapseRule on real BeliefState)
    rho_collapse = init_state(3, prior=[0.7, 0.2, 0.1], coherence=0.1)
    state3 = BeliefState(question=question, stances=stances, rho=rho_collapse)
    rule = CollapseRule(trigger="conflict", threshold=0.5)
    # Force collapse by setting collapsed directly and adding history
    state3.collapsed = True
    state3.collapsed_index = 0
    state3.history.append({"type": "collapse", "index": 0, "stance": stances[0]})
    print("\n=== Natural description (collapsed) ===")
    print(describe_belief(state3, "natural"))

    # Reopened state
    rho_reopen = init_state(3, prior=[0.4, 0.35, 0.25], coherence=0.1)
    state4 = BeliefState(question=question, stances=stances, rho=rho_reopen)
    state4.collapsed = False
    state4.collapsed_index = None
    state4.history.append({"type": "reopened", "index": 0, "stance": stances[0]})
    print("\n=== Natural description (reopened) ===")
    print(describe_belief(state4, "natural"))

    print("\n=== Debug description ===")
    print(describe_belief(state2, "debug"))

    # Test system prompt
    print("\n=== System prompt ===")
    prompt = build_system_prompt(state1, journal_ctx="Previous session: debated existence of free will.")
    print(prompt[:800] + "...")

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
    for m in messages:
        print(f"  {m['role']}: {m['content'][:40]}...")

    # Test belief update note
    print("\n=== Belief update note ===")
    note = format_belief_update_note(
        "Mathematical truths exist necessarily",
        "support", 1, 0.6,
        [0.3, 0.3, 0.4],
        [0.2, 0.5, 0.3],
        stances=stances,
        collapsed=True,
    )
    print(note)

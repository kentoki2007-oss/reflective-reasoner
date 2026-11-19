"""
Tests for the prompt builder module.
Run with: pytest tests/test_prompt_builder.py -v
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lm.prompt_builder import (
    describe_belief,
    build_system_prompt,
    build_messages,
    format_belief_update_note,
    Message,
    estimate_tokens,
    ENTROPY_BINS,
    _entropy_to_bin,
    _round_to_5pct,
)


class MockState:
    """Mock BeliefState for testing."""
    def __init__(self, probs, history=None):
        self._probs = probs
        self.history = history or []

    def stance_probs(self):
        import torch
        return torch.tensor(self._probs, dtype=torch.float32)


def test_round_to_5pct():
    assert _round_to_5pct(0.0) == 0
    assert _round_to_5pct(0.02) == 0
    assert _round_to_5pct(0.03) == 5
    assert _round_to_5pct(0.50) == 50
    assert _round_to_5pct(0.72) == 70
    assert _round_to_5pct(0.73) == 75
    assert _round_to_5pct(0.87) == 85
    assert _round_to_5pct(0.98) == 100
    assert _round_to_5pct(1.0) == 100


def test_entropy_bins():
    # Test bin boundaries
    assert _entropy_to_bin(0.05).label == "very certain"
    assert _entropy_to_bin(0.15).label == "fairly confident"
    assert _entropy_to_bin(0.35).label == "somewhat uncertain"
    assert _entropy_to_bin(0.60).label == "uncertain"
    assert _entropy_to_bin(0.90).label == "very uncertain"
    assert _entropy_to_bin(1.0).label == "very uncertain"


def test_describe_belief_natural_confident():
    """Test natural description for confident state."""
    # With 3 stances, need ~95% for 'fairly confident' bin
    state = MockState([0.95, 0.025, 0.025])
    desc = describe_belief(state, "natural")
    assert "Leaning toward stance 0" in desc
    assert "95%" in desc
    assert "very certain" in desc or "fairly confident" in desc
    assert "collapsed" not in desc
    assert "reopened" not in desc


def test_describe_belief_natural_uncertain():
    """Test natural description for uncertain state."""
    state = MockState([0.34, 0.33, 0.33])
    desc = describe_belief(state, "natural")
    assert "Leaning toward stance 0" in desc
    assert "35%" in desc or "30%" in desc
    assert "uncertain" in desc or "very uncertain" in desc


def test_describe_belief_natural_collapsed():
    """Test natural description for collapsed state."""
    state = MockState([0.7, 0.2, 0.1], history=[{"event": "collapse"}])
    desc = describe_belief(state, "natural")
    assert "(collapsed)" in desc


def test_describe_belief_natural_reopened():
    """Test natural description for reopened state."""
    state = MockState([0.4, 0.35, 0.25], history=[{"event": "reopen"}])
    desc = describe_belief(state, "natural")
    assert "(reopened after collapse)" in desc


def test_describe_belief_debug():
    """Test debug description."""
    state = MockState([0.6, 0.3, 0.1])
    desc = describe_belief(state, "debug")
    assert "Stances:" in desc
    assert "Lead: stance 0" in desc
    assert "Shannon entropy:" in desc
    assert "Entropy bin:" in desc
    assert "History length: 0" in desc


def test_describe_belief_debug_with_history():
    """Test debug description with history."""
    state = MockState([0.6, 0.3, 0.1], history=[{"event": "update"}, {"event": "collapse"}])
    desc = describe_belief(state, "debug")
    assert "History length: 2" in desc
    assert "Status: COLLAPSED" in desc


def test_build_system_prompt_basic():
    """Test basic system prompt building."""
    state = MockState([0.7, 0.2, 0.1])
    prompt = build_system_prompt(state)
    assert "thoughtful reasoner" in prompt.lower()
    assert "Current belief:" in prompt
    assert "Leaning toward stance 0" in prompt
    assert "Rules:" in prompt


def test_build_system_prompt_with_journal():
    """Test system prompt with journal context."""
    state = MockState([0.7, 0.2, 0.1])
    journal = "Previous session: debated free will. Collapsed to compatibilism."
    prompt = build_system_prompt(state, journal_ctx=journal)
    assert "Journal context:" in prompt
    assert "free will" in prompt
    assert "compatibilism" in prompt


def test_build_system_prompt_custom_persona():
    """Test system prompt with custom persona."""
    state = MockState([0.7, 0.2, 0.1])
    custom_persona = "You are a skeptical scientist."
    prompt = build_system_prompt(state, persona=custom_persona)
    assert "skeptical scientist" in prompt


def test_build_system_prompt_custom_rules():
    """Test system prompt with custom rules."""
    state = MockState([0.7, 0.2, 0.1])
    custom_rules = "Custom rule: always be concise."
    prompt = build_system_prompt(state, rules=custom_rules)
    assert "always be concise" in prompt


def test_build_system_prompt_config():
    """Test system prompt with config object."""
    from lm.prompt_builder import SystemPromptConfig
    state = MockState([0.7, 0.2, 0.1])
    config = SystemPromptConfig(persona="Test persona", rules="Test rules", include_journal=False)
    prompt = build_system_prompt(state, journal_ctx="Should not appear", config=config)
    assert "Test persona" in prompt
    assert "Test rules" in prompt
    assert "Journal context:" not in prompt


def test_build_messages_basic():
    """Test basic message building."""
    history = [
        Message("user", "Hello"),
        Message("assistant", "Hi there"),
    ]
    messages = build_messages("System prompt", history, "New message", max_tokens=1000)
    assert len(messages) == 4  # system + 2 history + user
    assert messages[0].role == "system"
    assert messages[0].content == "System prompt"
    assert messages[-1].role == "user"
    assert messages[-1].content == "New message"


def test_build_messages_token_budget():
    """Test message building respects token budget."""
    # Each message ~10 tokens, budget = 35 tokens
    history = [
        Message("user", "A" * 40),  # ~10 tokens
        Message("assistant", "B" * 40),
        Message("user", "C" * 40),
        Message("assistant", "D" * 40),
    ]
    # System (5) + new user (5) = 10, leaves 25 for history = 2 messages
    messages = build_messages("Sys" * 2, history, "New" * 2, max_tokens=35,
                              token_estimate_fn=lambda s: len(s) // 4)
    # Should keep system + 2 most recent history + new user
    assert len(messages) <= 5  # system + up to 3 history + user


def test_build_messages_never_drops_system():
    """Test that system prompt is never dropped even with tiny budget."""
    history = [Message("user", "X" * 1000)]
    messages = build_messages("System", history, "User", max_tokens=10,
                              token_estimate_fn=lambda s: len(s))
    assert len(messages) == 2  # system + user only
    assert messages[0].role == "system"
    assert messages[0].content == "System"


def test_build_messages_empty_history():
    """Test message building with empty history."""
    messages = build_messages("System", [], "User message", max_tokens=100)
    assert len(messages) == 2
    assert messages[0].role == "system"
    assert messages[1].role == "user"


def test_format_belief_update_note_support():
    """Test belief update note for support argument."""
    note = format_belief_update_note(
        "Evidence supports stance 1",
        "support", 1, 0.7,
        [0.5, 0.3, 0.2],
        [0.3, 0.6, 0.1],
    )
    assert "supporting stance 1" in note
    assert "strength 0.7" in note
    assert "Lead stance shifted from 0" in note
    assert "to 1" in note


def test_format_belief_update_note_oppose():
    """Test belief update note for oppose argument."""
    note = format_belief_update_note(
        "Evidence opposes stance 0",
        "oppose", 0, 0.5,
        [0.6, 0.2, 0.2],
        [0.3, 0.4, 0.3],
    )
    assert "opposing stance 0" in note
    assert "strength 0.5" in note
    assert "Lead stance shifted from 0" in note
    assert "to 1" in note


def test_format_belief_update_note_neutral():
    """Test belief update note for neutral argument."""
    note = format_belief_update_note(
        "Neutral comment",
        "neutral", None, 0.1,
        [0.4, 0.3, 0.3],
        [0.38, 0.32, 0.3],
    )
    assert "neutral" in note
    assert "strength 0.1" in note
    assert "Confidence in stance 0" in note


def test_format_belief_update_note_collapsed():
    """Test belief update note with collapse."""
    note = format_belief_update_note(
        "Decisive argument",
        "support", 2, 0.9,
        [0.3, 0.3, 0.4],
        [0.1, 0.1, 0.8],
        collapsed=True,
    )
    assert "BELIEF COLLAPSED" in note


def test_format_belief_update_note_reopened():
    """Test belief update note with reopen."""
    note = format_belief_update_note(
        "New counter-evidence",
        "oppose", 0, 0.6,
        [0.1, 0.1, 0.8],
        [0.4, 0.3, 0.3],
        reopened=True,
    )
    assert "BELIEF REOPENED" in note


def test_estimate_tokens():
    """Test token estimation."""
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 100) == 25


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
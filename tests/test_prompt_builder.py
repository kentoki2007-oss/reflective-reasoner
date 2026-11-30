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

import torch
from belief.state import init_state, BeliefState
from belief.collapse import CollapseRule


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


def test_describe_belief_natural_near_uniform():
    """Test natural description for near-uniform state (snapshot)."""
    question = "Is free will compatible with determinism?"
    stances = [
        "Compatibilism: free will and determinism can coexist",
        "Libertarianism: free will requires indeterminism",
        "Hard determinism: free will is an illusion",
    ]
    rho = init_state(3, prior=[0.34, 0.33, 0.33], coherence=0.1)
    state = BeliefState(question=question, stances=stances, rho=rho)
    desc = describe_belief(state, "natural")

    # Check structure
    assert "Question: Is free will compatible with determinism?" in desc
    assert "Stances:" in desc
    assert "Compatibilism" in desc
    assert "Libertarianism" in desc
    assert "Hard determinism" in desc
    assert "35%" in desc or "30%" in desc  # rounded percentages
    assert "Currently leaning toward:" in desc
    assert "Overall:" in desc
    assert "uncertain" in desc or "very uncertain" in desc

    # No physics jargon in natural mode
    forbidden = ["superposition", "collapse", "density matrix", "measurement", "quantum", "born", "von neumann"]
    for word in forbidden:
        assert word not in desc.lower(), f"Forbidden word '{word}' found in natural description"


def test_describe_belief_natural_leaning():
    """Test natural description for leaning state (snapshot)."""
    question = "Is free will compatible with determinism?"
    stances = [
        "Compatibilism: free will and determinism can coexist",
        "Libertarianism: free will requires indeterminism",
        "Hard determinism: free will is an illusion",
    ]
    rho = init_state(3, prior=[0.65, 0.25, 0.10], coherence=0.2)
    state = BeliefState(question=question, stances=stances, rho=rho)
    desc = describe_belief(state, "natural")

    assert "Question:" in desc
    assert "Stances:" in desc
    assert "Currently leaning toward: \"Compatibilism: free will and determinism can coexist\"" in desc
    assert "65%" in desc or "60%" in desc
    # With 65/25/10 split, normalized Shannon entropy ~0.78 -> "very uncertain"
    assert "very uncertain" in desc or "uncertain" in desc


def test_describe_belief_natural_collapsed():
    """Test natural description for collapsed state via CollapseRule on real BeliefState."""
    question = "Is free will compatible with determinism?"
    stances = [
        "Compatibilism: free will and determinism can coexist",
        "Libertarianism: free will requires indeterminism",
        "Hard determinism: free will is an illusion",
    ]
    rho = init_state(3, prior=[0.7, 0.2, 0.1], coherence=0.1)
    state = BeliefState(question=question, stances=stances, rho=rho)

    # Use CollapseRule to trigger collapse
    rule = CollapseRule(trigger="conflict", threshold=0.5)
    # Manually set collapsed since we're testing the description, not the rule logic
    state.collapsed = True
    state.collapsed_index = 0
    state.history.append({"type": "collapse", "index": 0, "stance": stances[0]})

    desc = describe_belief(state, "natural")

    assert "I've committed to this position." in desc
    assert "Currently leaning toward: \"Compatibilism: free will and determinism can coexist\"" in desc

    # No physics jargon
    forbidden = ["superposition", "density matrix", "measurement", "quantum", "born", "von neumann"]
    for word in forbidden:
        assert word not in desc.lower()


def test_describe_belief_natural_reopened():
    """Test natural description for reopened state."""
    question = "Is free will compatible with determinism?"
    stances = [
        "Compatibilism: free will and determinism can coexist",
        "Libertarianism: free will requires indeterminism",
        "Hard determinism: free will is an illusion",
    ]
    rho = init_state(3, prior=[0.4, 0.35, 0.25], coherence=0.1)
    state = BeliefState(question=question, stances=stances, rho=rho)
    state.collapsed = False
    state.collapsed_index = None
    state.history.append({"type": "reopened", "index": 0, "stance": stances[0]})

    desc = describe_belief(state, "natural")

    assert "I'm reconsidering my position." in desc


def test_describe_belief_natural_latest_non_update_event_wins():
    """Test that latest non-update event (collapse/reopened) wins.

    Note: collapsed state uses state.collapsed flag (set by the system),
    while reopened is detected from history since there's no state.reopened flag.
    """
    question = "Test question"
    stances = ["A", "B", "C"]
    rho = init_state(3, prior=[0.4, 0.35, 0.25], coherence=0.1)
    state = BeliefState(question=question, stances=stances, rho=rho)

    # History: update, collapse, update, reopened -> should show reopened
    state.history = [
        {"type": "update", "label": "arg1"},
        {"type": "collapse", "index": 0},
        {"type": "update", "label": "arg2"},
        {"type": "reopened", "index": 0},
    ]
    # collapsed flag should be False (reopened overrides)
    state.collapsed = False
    desc = describe_belief(state, "natural")
    assert "I'm reconsidering my position." in desc
    assert "I've committed" not in desc

    # History: update, reopened, update, collapse -> should show collapsed
    state.history = [
        {"type": "update", "label": "arg1"},
        {"type": "reopened", "index": 0},
        {"type": "update", "label": "arg2"},
        {"type": "collapse", "index": 1},
    ]
    # collapsed flag should be True
    state.collapsed = True
    desc = describe_belief(state, "natural")
    assert "I've committed to this position." in desc
    assert "I'm reconsidering" not in desc


def test_describe_belief_debug():
    """Test debug description."""
    question = "Test question"
    stances = ["A", "B", "C"]
    rho = init_state(3, prior=[0.6, 0.3, 0.1], coherence=0.1)
    state = BeliefState(question=question, stances=stances, rho=rho)
    desc = describe_belief(state, "debug")
    assert "Stances:" in desc
    assert "Lead: stance 0" in desc
    assert "Shannon entropy:" in desc
    assert "Entropy bin:" in desc
    assert "History length: 0" in desc


def test_describe_belief_debug_with_history():
    """Test debug description with history."""
    question = "Test question"
    stances = ["A", "B", "C"]
    rho = init_state(3, prior=[0.6, 0.3, 0.1], coherence=0.1)
    state = BeliefState(question=question, stances=stances, rho=rho)
    state.history = [{"event": "update"}, {"event": "collapse"}]
    # Also set collapsed for debug status
    state.collapsed = True
    desc = describe_belief(state, "debug")
    assert "History length: 2" in desc
    assert "Status: COLLAPSED" in desc


def test_build_system_prompt_basic():
    """Test basic system prompt building."""
    question = "Test question"
    stances = ["A", "B", "C"]
    rho = init_state(3, prior=[0.7, 0.2, 0.1], coherence=0.1)
    state = BeliefState(question=question, stances=stances, rho=rho)
    prompt = build_system_prompt(state)
    assert "thoughtful reasoner" in prompt.lower()
    assert "Current belief:" in prompt
    assert "Question: Test question" in prompt
    assert "Stances:" in prompt
    assert "Currently leaning toward:" in prompt
    assert "Rules:" in prompt


def test_build_system_prompt_with_journal():
    """Test system prompt with journal context."""
    question = "Test question"
    stances = ["A", "B", "C"]
    rho = init_state(3, prior=[0.7, 0.2, 0.1], coherence=0.1)
    state = BeliefState(question=question, stances=stances, rho=rho)
    journal = "Previous session: debated free will. Collapsed to compatibilism."
    prompt = build_system_prompt(state, journal_ctx=journal)
    assert "Journal context:" in prompt
    assert "free will" in prompt
    assert "compatibilism" in prompt


def test_build_system_prompt_custom_persona():
    """Test system prompt with custom persona."""
    question = "Test question"
    stances = ["A", "B", "C"]
    rho = init_state(3, prior=[0.7, 0.2, 0.1], coherence=0.1)
    state = BeliefState(question=question, stances=stances, rho=rho)
    custom_persona = "You are a skeptical scientist."
    prompt = build_system_prompt(state, persona=custom_persona)
    assert "skeptical scientist" in prompt


def test_build_system_prompt_custom_rules():
    """Test system prompt with custom rules."""
    question = "Test question"
    stances = ["A", "B", "C"]
    rho = init_state(3, prior=[0.7, 0.2, 0.1], coherence=0.1)
    state = BeliefState(question=question, stances=stances, rho=rho)
    custom_rules = "Custom rule: always be concise."
    prompt = build_system_prompt(state, rules=custom_rules)
    assert "always be concise" in prompt


def test_build_system_prompt_config():
    """Test system prompt with config object."""
    from lm.prompt_builder import SystemPromptConfig
    question = "Test question"
    stances = ["A", "B", "C"]
    rho = init_state(3, prior=[0.7, 0.2, 0.1], coherence=0.1)
    state = BeliefState(question=question, stances=stances, rho=rho)
    config = SystemPromptConfig(persona="Test persona", rules="Test rules", include_journal=False)
    prompt = build_system_prompt(state, journal_ctx="Should not appear", config=config)
    assert "Test persona" in prompt
    assert "Test rules" in prompt
    assert "Journal context:" not in prompt


def test_build_messages_basic():
    """Test basic message building returns list[dict]."""
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
    messages = build_messages("System prompt", history, "New message", max_tokens=1000)
    assert len(messages) == 4  # system + 2 history + user
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "System prompt"
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == "New message"
    # All should be dicts
    for m in messages:
        assert isinstance(m, dict)
        assert "role" in m
        assert "content" in m


def test_build_messages_token_budget():
    """Test message building respects token budget."""
    history = [
        {"role": "user", "content": "A" * 40},  # ~10 tokens
        {"role": "assistant", "content": "B" * 40},
        {"role": "user", "content": "C" * 40},
        {"role": "assistant", "content": "D" * 40},
    ]
    # System (5) + new user (5) = 10, leaves 25 for history = 2 messages (1 pair)
    messages = build_messages("Sys" * 2, history, "New" * 2, max_tokens=35,
                              token_estimate_fn=lambda s: len(s) // 4)
    # Should keep system + 1 pair (2 messages) + new user = 4 total
    assert len(messages) == 4


def test_build_messages_never_drops_system():
    """Test that system prompt is never dropped even with tiny budget."""
    history = [Message("user", "X" * 1000)]
    messages = build_messages("System", history, "User", max_tokens=10,
                              token_estimate_fn=lambda s: len(s))
    assert len(messages) == 2  # system + user only
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "System"


def test_build_messages_never_starts_with_assistant():
    """Test that message list never starts with assistant (after system)."""
    history = [
        {"role": "assistant", "content": "Orphaned assistant message"},
        {"role": "user", "content": "User 1"},
        {"role": "assistant", "content": "Assistant 1"},
    ]
    messages = build_messages("System", history, "New user", max_tokens=1000)
    # First non-system should be user
    non_system = [m for m in messages if m["role"] != "system"]
    assert non_system[0]["role"] == "user"


def test_build_messages_empty_history():
    """Test message building with empty history."""
    messages = build_messages("System", [], "User message", max_tokens=100)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_build_messages_trims_pairs():
    """Test that trimming removes oldest user/assistant pairs together."""
    history = [
        {"role": "user", "content": "Old user"},
        {"role": "assistant", "content": "Old assistant"},
        {"role": "user", "content": "Recent user"},
        {"role": "assistant", "content": "Recent assistant"},
    ]
    # Budget only allows system + 1 pair + new user
    # "Sys"=3chars, "New"=3chars = 0 tokens each (//4)
    # "Recent user"=11chars=2 tokens, "Recent assistant"=16chars=4 tokens = 6 tokens
    # "Old user"=8chars=2 tokens, "Old assistant"=14chars=3 tokens = 5 tokens
    # Need max_tokens < 6+5 = 11 to force dropping oldest pair
    # Use max_tokens=8 (allows system+new_user+recent_pair=6, not old_pair=5)
    messages = build_messages("Sys", history, "New", max_tokens=8,
                              token_estimate_fn=lambda s: len(s) // 4)
    # Should keep the most recent pair
    non_system = [m for m in messages if m["role"] != "system"]
    assert non_system[0]["content"] == "Recent user"
    assert non_system[1]["content"] == "Recent assistant"
    assert non_system[2]["content"] == "New"


def test_format_belief_update_note_support():
    """Test belief update note for support argument."""
    stances = ["Compatibilism", "Libertarianism", "Hard determinism"]
    note = format_belief_update_note(
        "Evidence supports stance 1",
        "support", 1, 0.7,
        [0.5, 0.3, 0.2],
        [0.3, 0.6, 0.1],
        stances=stances,
    )
    assert "Argument: Evidence supports stance 1" in note
    # No oracle labels (kind/target_stance/strength) in the note
    assert "supporting" not in note
    assert "strength" not in note
    assert 'Lead stance shifted from "Compatibilism"' in note
    assert 'to "Libertarianism"' in note


def test_format_belief_update_note_oppose():
    """Test belief update note for oppose argument."""
    stances = ["Compatibilism", "Libertarianism", "Hard determinism"]
    note = format_belief_update_note(
        "Evidence opposes stance 0",
        "oppose", 0, 0.5,
        [0.6, 0.2, 0.2],
        [0.3, 0.4, 0.3],
        stances=stances,
    )
    assert "Argument: Evidence opposes stance 0" in note
    # No oracle labels in the note
    assert "opposing" not in note
    assert "strength" not in note
    assert 'Lead stance shifted from "Compatibilism"' in note
    assert 'to "Libertarianism"' in note


def test_format_belief_update_note_neutral():
    """Test belief update note for neutral argument."""
    stances = ["Compatibilism", "Libertarianism", "Hard determinism"]
    note = format_belief_update_note(
        "Neutral comment",
        "neutral", None, 0.1,
        [0.4, 0.3, 0.3],
        [0.38, 0.32, 0.3],
        stances=stances,
    )
    assert "Argument: Neutral comment" in note
    # No oracle labels (kind/strength) in the note
    assert "neutral" not in note.lower().replace("argument: neutral comment", "")
    assert "strength" not in note
    assert 'Confidence in "Compatibilism"' in note


def test_format_belief_update_note_collapsed():
    """Test belief update note with collapse."""
    stances = ["Compatibilism", "Libertarianism", "Hard determinism"]
    note = format_belief_update_note(
        "Decisive argument",
        "support", 2, 0.9,
        [0.3, 0.3, 0.4],
        [0.1, 0.1, 0.8],
        stances=stances,
        collapsed=True,
    )
    assert "I've committed to this position." in note


def test_format_belief_update_note_reopened():
    """Test belief update note with reopen."""
    stances = ["Compatibilism", "Libertarianism", "Hard determinism"]
    note = format_belief_update_note(
        "New counter-evidence",
        "oppose", 0, 0.6,
        [0.1, 0.1, 0.8],
        [0.4, 0.3, 0.3],
        stances=stances,
        reopened=True,
    )
    assert "I'm reconsidering my position." in note


def test_estimate_tokens():
    """Test token estimation."""
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 100) == 25


def test_journal_ctx_none_works():
    """Test that journal_ctx=None works without error."""
    question = "Test question"
    stances = ["A", "B", "C"]
    rho = init_state(3, prior=[0.7, 0.2, 0.1], coherence=0.1)
    state = BeliefState(question=question, stances=stances, rho=rho)
    prompt = build_system_prompt(state, journal_ctx=None)
    assert "Journal context:" not in prompt


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
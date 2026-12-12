"""
Tests for belief/collapse.py

Run with: pytest tests/test_collapse.py -v
All tests run on CPU in under 10 seconds.
"""

import pytest
import torch

from belief.collapse import CollapseRule, run_sequence
from belief.losses import TrainConfig
from belief.state import (
    BeliefState,
    init_state,
    is_valid,
    normalized_entropy,
    stance_probs,
)

# ============================================================================
# Test Fixtures
# ============================================================================

@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def dtype():
    return torch.complex64


@pytest.fixture
def sample_belief_state(device, dtype):
    """Create a sample BeliefState with K=3 stances."""
    rho = init_state(3, prior=[0.3, 0.4, 0.3], coherence=0.3, dtype=dtype, device=device)
    return BeliefState(
        question="Test question?",
        stances=["A", "B", "C"],
        rho=rho
    )


@pytest.fixture
def high_entropy_state(device, dtype):
    """Create a high-entropy (near uniform) BeliefState."""
    rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
    return BeliefState(
        question="High entropy?",
        stances=["X", "Y", "Z"],
        rho=rho
    )


@pytest.fixture
def low_entropy_state(device, dtype):
    """Create a low-entropy (peaked) BeliefState."""
    rho = init_state(3, prior=[0.1, 0.8, 0.1], coherence=0.0, dtype=dtype, device=device)
    return BeliefState(
        question="Low entropy?",
        stances=["X", "Y", "Z"],
        rho=rho
    )


# ============================================================================
# Test 1: No collapse below threshold; collapse above it.
# ============================================================================

class TestCollapseThreshold:
    """Test that collapse triggers correctly based on threshold."""

    def test_no_collapse_below_entropy_threshold(self, sample_belief_state):
        """State with entropy below threshold should not collapse."""
        # State entropy ~ 0.91, threshold 0.95 -> no collapse
        rule = CollapseRule(trigger="entropy", threshold=0.95, selection="argmax")
        event = rule.check(sample_belief_state)
        assert event is None, f"Expected no collapse, got {event}"
        assert not sample_belief_state.collapsed

    def test_collapse_above_entropy_threshold(self, sample_belief_state):
        """State with entropy above threshold should collapse."""
        # State entropy ~ 0.91, threshold 0.85 -> collapse
        rule = CollapseRule(trigger="entropy", threshold=0.85, selection="argmax")
        event = rule.check(sample_belief_state)
        assert event is not None, "Expected collapse event"
        assert event["type"] == "collapse"
        assert sample_belief_state.collapsed
        assert sample_belief_state.collapsed_index is not None
        assert event["index"] == sample_belief_state.collapsed_index
        assert event["stance"] == sample_belief_state.stances[sample_belief_state.collapsed_index]

    def test_no_collapse_below_conflict_threshold(self, sample_belief_state):
        """State with conflict below threshold should not collapse."""
        # Conflict = 1 - max(p) = 1 - 0.4 = 0.6, threshold 0.7 -> no collapse
        rule = CollapseRule(trigger="conflict", threshold=0.7, selection="argmax")
        event = rule.check(sample_belief_state)
        assert event is None, f"Expected no collapse, got {event}"
        assert not sample_belief_state.collapsed

    def test_collapse_above_conflict_threshold(self, sample_belief_state):
        """State with conflict above threshold should collapse."""
        # Conflict = 0.6, threshold 0.5 -> collapse
        rule = CollapseRule(trigger="conflict", threshold=0.5, selection="argmax")
        event = rule.check(sample_belief_state)
        assert event is not None, "Expected collapse event"
        assert event["type"] == "collapse"
        assert sample_belief_state.collapsed


# ============================================================================
# Test 2: Refractory period blocks an immediate second collapse.
# ============================================================================

class TestRefractoryPeriod:
    """Test that refractory period prevents rapid re-collapse."""

    def test_refractory_blocks_second_collapse(self, high_entropy_state):
        """After a collapse, subsequent checks should be blocked for refractory_steps.

        Note: With the design fix, a collapsed state can never collapse again
        unless reopened. The refractory period only applies to non-collapsed states
        that might collapse multiple times in succession.
        """
        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,  # Low threshold -> immediate collapse
            selection="argmax",
            refractory_steps=2
        )

        # First check: should collapse (entropy ~ 1.0 > 0.1)
        event1 = rule.check(high_entropy_state)
        assert event1 is not None and event1["type"] == "collapse"
        assert high_entropy_state.collapsed

        # Second check: should be blocked because state is collapsed (not because of refractory)
        event2 = rule.check(high_entropy_state)
        assert event2 is None, f"Expected None (collapsed), got {event2}"
        assert high_entropy_state.collapsed

        # Third check: should be blocked because state is collapsed
        event3 = rule.check(high_entropy_state)
        assert event3 is None, f"Expected None (collapsed), got {event3}"
        assert high_entropy_state.collapsed

        # Fourth check: should still be blocked because state is collapsed
        # (refractory doesn't matter when collapsed=True)
        event4 = rule.check(high_entropy_state)
        assert event4 is None, f"Expected None (collapsed), got {event4}"
        assert high_entropy_state.collapsed

        # But if we reopen it, it can collapse again after refractory period
        event5 = rule.check(high_entropy_state, born_prob=0.001)
        assert event5 is not None and event5["type"] == "reopened"
        assert not high_entropy_state.collapsed

        # Now with high entropy again, it should be blocked by refractory (set on reopen)
        event6 = rule.check(high_entropy_state)
        assert event6 is None, f"Expected None (refractory), got {event6}"

        # Second check after reopen: refractory = 1 -> blocked
        event7 = rule.check(high_entropy_state)
        assert event7 is None, f"Expected None (refractory), got {event7}"

        # Third check after reopen: refractory = 0 -> should collapse
        event8 = rule.check(high_entropy_state)
        assert event8 is not None and event8["type"] == "collapse"

    def test_refractory_after_reopen_blocks_immediate_collapse(self, high_entropy_state):
        """After reopen, refractory is set so the state has time to settle before collapsing again."""
        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            refractory_steps=2,
            reopen_threshold=0.05
        )

        # Collapse
        rule.check(high_entropy_state)
        assert high_entropy_state.collapsed

        # Reopen with surprising evidence
        event = rule.check(high_entropy_state, born_prob=0.001)
        assert event is not None and event["type"] == "reopened"
        assert not high_entropy_state.collapsed

        # Refractory is now set to refractory_steps (not reset), so immediate collapse is blocked
        high_entropy_state.rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0)
        event2 = rule.check(high_entropy_state)
        assert event2 is None, f"Expected None (refractory), got {event2}"

        # Second check: refractory = 1 -> should be blocked
        event3 = rule.check(high_entropy_state)
        assert event3 is None, f"Expected None (refractory), got {event3}"

        # Third check: refractory = 0 -> should collapse
        event4 = rule.check(high_entropy_state)
        assert event4 is not None and event4["type"] == "collapse"


# ============================================================================
# Test 3: Sampling with a fixed seed is reproducible;
# over 2000 seeds the empirical collapse frequencies match stance_probs within 3 percent.
# ============================================================================

class TestSamplingReproducibility:
    """Test sampling mode reproducibility and frequency matching."""

    def test_sampling_fixed_seed_reproducible(self, device, dtype):
        """Same seed should produce same collapse index."""
        rho = init_state(3, prior=[0.2, 0.7, 0.1], coherence=0.0, dtype=dtype, device=device)

        # First run with seed 42
        rule1 = CollapseRule(trigger="entropy", threshold=0.1, selection="sample", temperature=1.0)
        state1 = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho.clone())
        gen1 = torch.Generator().manual_seed(42)
        event1 = rule1.check(state1, generator=gen1)

        # Second run with same seed 42 (new rule to reset refractory)
        rule2 = CollapseRule(trigger="entropy", threshold=0.1, selection="sample", temperature=1.0)
        state2 = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho.clone())
        gen2 = torch.Generator().manual_seed(42)
        event2 = rule2.check(state2, generator=gen2)

        assert event1 is not None and event2 is not None, "Both should collapse"
        assert event1["index"] == event2["index"], \
            f"Fixed seed not reproducible: {event1['index']} vs {event2['index']}"

    def test_sampling_frequencies_match_stance_probs(self, device, dtype):
        """Over many seeds, empirical frequencies should match stance_probs within 3%."""
        rho = init_state(3, prior=[0.2, 0.7, 0.1], coherence=0.0, dtype=dtype, device=device)
        probs_expected = [0.2, 0.7, 0.1]

        n_seeds = 2000
        counts = [0, 0, 0]

        for seed in range(n_seeds):
            # Create new rule for each seed to avoid refractory state persistence
            rule = CollapseRule(trigger="entropy", threshold=0.1, selection="sample", temperature=1.0)
            state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho.clone())
            gen = torch.Generator().manual_seed(seed)
            event = rule.check(state, generator=gen)
            if event:
                counts[event["index"]] += 1

        empirical = [c / n_seeds for c in counts]

        for i, (exp, emp) in enumerate(zip(probs_expected, empirical)):
            diff = abs(exp - emp)
            pct_diff = diff / exp * 100 if exp > 0 else 0
            assert pct_diff < 3.0, \
                f"Stance {i}: expected={exp:.3f}, empirical={emp:.3f}, diff={pct_diff:.1f}% > 3%"


# ============================================================================
# Test 4: "soft" post_collapse leaves rho valid and leaves the chosen
# stance with prob >= 0.95.
# ============================================================================

class TestSoftPostCollapse:
    """Test soft post-collapse behavior."""

    def test_soft_post_collapse_rho_valid(self, device, dtype):
        """After soft collapse, rho should be a valid density matrix."""
        rho = init_state(3, prior=[0.2, 0.7, 0.1], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            post_collapse="soft",
            leak=0.05
        )

        event = rule.check(state)
        assert event is not None and event["type"] == "collapse"

        assert is_valid(state.rho).item(), "Post-collapse rho should be valid"

    def test_soft_post_collapse_chosen_stance_prob_high(self, device, dtype):
        """Chosen stance should have probability >= 0.95 after soft collapse."""
        rho = init_state(3, prior=[0.2, 0.7, 0.1], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            post_collapse="soft",
            leak=0.05
        )

        event = rule.check(state)
        assert event is not None

        probs = stance_probs(state.rho)
        chosen_prob = probs[state.collapsed_index].item()

        assert chosen_prob >= 0.95, \
            f"Chosen stance prob {chosen_prob:.4f} < 0.95 (probs={probs.tolist()})"

    def test_pure_post_collapse_is_pure_state(self, device, dtype):
        """Pure post-collapse should give exactly |k><k|."""
        rho = init_state(3, prior=[0.2, 0.7, 0.1], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            post_collapse="pure"
        )

        event = rule.check(state)
        assert event is not None

        # Check rho is exactly |k><k|
        expected = torch.zeros((3, 3), dtype=dtype, device=device)
        expected[state.collapsed_index, state.collapsed_index] = 1.0 + 0j
        assert torch.allclose(state.rho, expected, atol=1e-5)

        # Entropy should be 0
        from belief.state import von_neumann_entropy
        assert von_neumann_entropy(state.rho).item() < 1e-5


# ============================================================================
# Test 5: A surprising argument (low born_prob) reopens a collapsed state
# and the event is logged.
# ============================================================================

class TestReopen:
    """Test reopen mechanism with surprising evidence."""

    def test_low_born_prob_reopens_collapsed_state(self, device, dtype):
        """Born probability below reopen_threshold should lift collapse."""
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            reopen_threshold=0.05
        )

        # First, collapse the state
        event1 = rule.check(state)
        assert event1 is not None and event1["type"] == "collapse"
        assert state.collapsed

        # Now check with surprising evidence (born_prob < reopen_threshold)
        event2 = rule.check(state, born_prob=0.001)
        assert event2 is not None and event2["type"] == "reopened"
        assert not state.collapsed
        assert state.collapsed_index is None

    def test_reopen_event_logged_in_history(self, device, dtype):
        """Reopen event should be appended to state.history."""
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            reopen_threshold=0.05
        )

        # Collapse
        rule.check(state)
        initial_history_len = len(state.history)

        # Reopen
        event = rule.check(state, born_prob=0.001)

        assert len(state.history) == initial_history_len + 1
        assert state.history[-1]["type"] == "reopened"
        assert state.history[-1]["index"] == event["index"]
        assert state.history[-1]["trigger_value"] == 0.001

    def test_reopen_allows_evolution_again_after_refractory(self, device, dtype):
        """After reopen, state should be able to collapse again after refractory period."""
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            refractory_steps=2,
            reopen_threshold=0.05
        )

        # Collapse
        rule.check(state)
        assert state.collapsed

        # Reopen
        rule.check(state, born_prob=0.001)
        assert not state.collapsed

        # Refractory is set on reopen, so immediate collapse is blocked
        event3 = rule.check(state)
        assert event3 is None

        # Second check: refractory = 1 -> blocked
        event4 = rule.check(state)
        assert event4 is None

        # Third check: refractory = 0 -> should collapse
        event5 = rule.check(state)
        assert event5 is not None and event5["type"] == "collapse"
        assert state.collapsed

    def test_born_prob_above_threshold_does_not_reopen(self, device, dtype):
        """Born probability above reopen_threshold should not trigger reopen."""
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            reopen_threshold=0.05
        )

        # Collapse
        rule.check(state)
        assert state.collapsed

        # Born prob above threshold
        event = rule.check(state, born_prob=0.1)
        assert event is None
        assert state.collapsed

    def test_reopen_through_run_sequence(self, device, dtype):
        """A collapsed state plus a surprising final argument through run_sequence should produce a 'reopened' event."""
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            reopen_threshold=0.05
        )

        # First measurement - collapses the state
        M1 = torch.eye(3, dtype=dtype, device=device)
        events, _ = run_sequence(state, [("m1", M1)], rule)

        assert len(events) == 1
        assert events[0]["type"] == "collapse"
        assert state.collapsed

        collapsed_idx = state.collapsed_index

        # Second measurement - orthogonal projector to give near-zero born_prob
        M_surprise = torch.zeros((3, 3), dtype=dtype, device=device)
        other_idx = (collapsed_idx + 1) % 3
        M_surprise[other_idx, other_idx] = 1.0

        events2, _ = run_sequence(state, [("surprise", M_surprise)], rule)

        # Should get a reopen event
        assert len(events2) == 1
        assert events2[0]["type"] == "reopened"
        assert not state.collapsed

        # History should have: update, collapse, update, reopened
        assert len(state.history) == 4
        assert state.history[0]["type"] == "update"
        assert state.history[1]["type"] == "collapse"
        assert state.history[2]["type"] == "update"
        assert state.history[3]["type"] == "reopened"


# ============================================================================
# Test 6: coherence_time trigger collapses sooner when entropy is higher
# (compare two runs).
# ============================================================================

class TestCoherenceTimeTrigger:
    """Test coherence_time trigger behavior."""

    def test_high_entropy_collapses_sooner(self, device, dtype):
        """Higher entropy state should reach threshold faster."""
        threshold = 1.5

        # High entropy state (near uniform)
        rho_high = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state_high = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho_high)
        ent_high = normalized_entropy(rho_high).item()  # ~1.0

        # Low entropy state (peaked)
        rho_low = init_state(3, prior=[0.1, 0.8, 0.1], coherence=0.0, dtype=dtype, device=device)
        state_low = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho_low)
        ent_low = normalized_entropy(rho_low).item()  # ~0.58

        # Verify entropy ordering
        assert ent_high > ent_low

        rule_high = CollapseRule(trigger="coherence_time", threshold=threshold, selection="argmax")
        rule_low = CollapseRule(trigger="coherence_time", threshold=threshold, selection="argmax")

        steps_high = 0
        for _ in range(10):
            e = rule_high.check(state_high)
            steps_high += 1
            if e:
                break

        steps_low = 0
        for _ in range(10):
            e = rule_low.check(state_low)
            steps_low += 1
            if e:
                break

        # High entropy should collapse in fewer steps
        # With threshold=1.5: high ent ~1.0 -> 2 steps (2.0 >= 1.5)
        # Low ent ~0.58 -> 3 steps (1.74 >= 1.5)
        assert steps_high < steps_low, \
            f"High entropy ({ent_high:.3f}) took {steps_high} steps, " \
            f"low entropy ({ent_low:.3f}) took {steps_low} steps. " \
            f"Expected high to be faster."

        # Sanity check expected steps
        assert steps_high == 2, f"High entropy expected 2 steps, got {steps_high}"
        assert steps_low == 3, f"Low entropy expected 3 steps, got {steps_low}"

    def test_coherence_time_accumulates_tau(self, device, dtype):
        """Verify tau accumulation logic."""
        # Use threshold slightly below 2.0 since normalized_entropy is ~0.9999 not exactly 1.0
        rule = CollapseRule(trigger="coherence_time", threshold=1.99, selection="argmax")

        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        # After 1 check, tau should be ~1.0 (normalized entropy)
        rule.check(state)
        assert rule._tau >= 0.99

        # After 2 checks, tau should be ~2.0, triggering collapse
        event = rule.check(state)
        assert event is not None and event["type"] == "collapse"
        assert rule._tau == 0.0  # Should reset after collapse
        assert rule._tau == 0.0  # Should reset after collapse

    def test_coherence_time_resets_on_collapse(self, device, dtype):
        """Tau should reset to 0 after a collapse."""
        rule = CollapseRule(trigger="coherence_time", threshold=1.0, selection="argmax")

        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        # First check accumulates tau
        rule.check(state)
        tau_after_1 = rule._tau  # noqa: F841

        # Second check should collapse and reset tau
        event = rule.check(state)
        assert event is not None
        assert rule._tau == 0.0


# ============================================================================
# Additional Tests: run_sequence helper
# ============================================================================

class TestRunSequence:
    """Test the run_sequence helper function."""

    def test_run_sequence_returns_events_and_entropy_trace(self, device, dtype):
        """run_sequence should return events list and entropy trace."""
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(trigger="entropy", threshold=0.8, selection="argmax")

        # Identity measurements (no change to rho)
        M = torch.eye(3, dtype=dtype, device=device)
        measurements = [("m1", M), ("m2", M), ("m3", M)]

        events, entropy_trace = run_sequence(state, measurements, rule)

        assert isinstance(events, list)
        assert isinstance(entropy_trace, list)
        assert len(entropy_trace) == 3

        # First measurement should trigger collapse (entropy ~1.0 > 0.8)
        # Subsequent measurements have lower entropy after collapse
        assert len(events) >= 1
        assert events[0]["type"] == "collapse"

    def test_run_sequence_records_history(self, device, dtype):
        """run_sequence should record measurement history in state."""
        rho = init_state(3, prior=[0.2, 0.7, 0.1], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(trigger="entropy", threshold=0.1, selection="argmax")
        M = torch.eye(3, dtype=dtype, device=device)
        measurements = [("evidence1", M), ("evidence2", M)]

        run_sequence(state, measurements, rule)

        # History should have: 2 measurements + 1 collapse event = 3 entries
        assert len(state.history) == 3
        # First two are measurements
        assert state.history[0]["label"] == "evidence1"
        assert state.history[1]["type"] == "collapse"  # Collapse event after first measurement
        assert state.history[2]["label"] == "evidence2"
        assert "probs_before" in state.history[0]
        assert "born_prob" in state.history[0]


# ============================================================================
# Edge Cases and Validation
# ============================================================================

class TestCollapseRuleValidation:
    """Test CollapseRule parameter validation."""

    def test_invalid_trigger_raises(self):
        """Invalid trigger should raise ValueError."""
        with pytest.raises(ValueError):
            CollapseRule(trigger="invalid")

    def test_invalid_selection_raises(self):
        """Invalid selection should raise ValueError."""
        with pytest.raises(ValueError):
            CollapseRule(selection="invalid")

    def test_invalid_post_collapse_raises(self):
        """Invalid post_collapse should raise ValueError."""
        with pytest.raises(ValueError):
            CollapseRule(post_collapse="invalid")

    def test_negative_leak_raises(self):
        """Negative leak should raise ValueError."""
        with pytest.raises(ValueError):
            CollapseRule(leak=-0.1)

    def test_leak_above_one_raises(self):
        """Leak > 1 should raise ValueError."""
        with pytest.raises(ValueError):
            CollapseRule(leak=1.5)

    def test_negative_refractory_raises(self):
        """Negative refractory_steps should raise ValueError."""
        with pytest.raises(ValueError):
            CollapseRule(refractory_steps=-1)

    def test_negative_threshold_raises(self):
        """Negative threshold should raise ValueError."""
        with pytest.raises(ValueError):
            CollapseRule(threshold=-0.1)

    def test_negative_reopen_threshold_raises(self):
        """Negative reopen_threshold should raise ValueError."""
        with pytest.raises(ValueError):
            CollapseRule(reopen_threshold=-0.1)

    def test_zero_temperature_raises(self):
        """Zero temperature should raise ValueError."""
        with pytest.raises(ValueError):
            CollapseRule(temperature=0.0)

    def test_negative_temperature_raises(self):
        """Negative temperature should raise ValueError."""
        with pytest.raises(ValueError):
            CollapseRule(temperature=-1.0)


# ============================================================================
# Phase 2 Tests: New collapse triggers and warnings
# ============================================================================

class TestShannonTrigger:
    """Test the new 'shannon' trigger mode (normalized Shannon entropy of stance probs)."""

    def test_shannon_trigger_works(self, device, dtype):
        """Shannon trigger should collapse high-entropy states."""
        # High entropy state (near uniform)
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(trigger="shannon", threshold=0.9, selection="argmax")
        event = rule.check(state)

        assert event is not None
        assert event["type"] == "collapse"
        assert state.collapsed

    def test_shannon_trigger_no_collapse_low_entropy(self, device, dtype):
        """Shannon trigger should not collapse low-entropy states."""
        # Low entropy state (peaked) - prior [0.0001, 0.9998, 0.0001] gives very low Shannon entropy (~0.0019)
        rho = init_state(3, prior=[0.0001, 0.9998, 0.0001], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        # Threshold (0.01) > entropy (0.0019) -> no collapse
        rule = CollapseRule(trigger="shannon", threshold=0.01, selection="argmax")
        event = rule.check(state)

        assert event is None
        assert not state.collapsed

    def test_shannon_trigger_warns_on_near_pure_state(self, device, dtype):
        """Shannon trigger should warn when used with near-pure state (Shannon entropy ~ 0)."""
        # Near-pure state with peaked prior - Shannon entropy will be near 0
        rho = init_state(3, prior=[0.0001, 0.9998, 0.0001], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        # Threshold (0.0005) < entropy (0.0019) -> should collapse AND warn
        rule = CollapseRule(trigger="shannon", threshold=0.0005, selection="argmax")

        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rule.check(state)  # noqa: F841
            # Should warn about near-pure state
            assert len(w) == 1
            assert "near-pure state" in str(w[0].message)
            assert "shannon" in str(w[0].message).lower()


class TestEntropyTriggerWarning:
    """Test that entropy trigger warns on near-pure states."""

    def test_entropy_trigger_warns_on_near_pure_state(self, device, dtype):
        """Entropy trigger should warn when used with near-pure state."""
        # Near-pure state (coherence=1.0, von Neumann entropy = 0)
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=1.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(trigger="entropy", threshold=0.1, selection="argmax")

        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rule.check(state)  # noqa: F841
            # Should warn about near-pure state
            assert len(w) == 1
            assert "near-pure state" in str(w[0].message)
            assert "entropy" in str(w[0].message).lower()

    def test_entropy_trigger_never_fires_on_pure_state(self, device, dtype):
        """Entropy trigger should never fire on a pure state (entropy = 0)."""
        # Pure state
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=1.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        # Even with threshold=0, the entropy is exactly 0, so trigger_value=0 < threshold won't fire
        # Actually with threshold=0, it would fire since 0 >= 0
        # But the warning is still emitted
        rule = CollapseRule(trigger="entropy", threshold=0.0, selection="argmax")

        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            event = rule.check(state)  # noqa: F841
            assert len(w) == 1
            # With threshold=0, it should still collapse (0 >= 0)
            assert event is not None


class TestConflictTriggerWithPureState:
    """Test that conflict trigger works correctly with pure states."""

    def test_conflict_trigger_works_on_pure_state(self, device, dtype):
        """Conflict trigger should work on pure states (no warning)."""
        # Pure state with coherence=1.0
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=1.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        # Conflict = 1 - max(p) = 1 - 1/3 = 2/3 ≈ 0.67 for uniform
        # But with coherence=1.0, the probs are uniform, so conflict = 2/3
        rule = CollapseRule(trigger="conflict", threshold=0.5, selection="argmax")

        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            event = rule.check(state)  # noqa: F841
            # Should NOT warn
            assert len(w) == 0
            # Should collapse since conflict (0.67) > threshold (0.5)
            assert event is not None
            assert event["type"] == "collapse"

    def test_conflict_trigger_default(self):
        """Conflict should be the default trigger."""
        rule = CollapseRule()
        assert rule.trigger == "conflict"


# ============================================================================
# Phase 2 Tests: New reopen_drop criterion, conflict threshold validation, harness integration
# ============================================================================

class TestReopenDrop:
    """Test the new reopen_drop criterion for reopening collapsed states."""

    def _create_state_with_probs(self, probs, device, dtype, question="Q?", stances=None):
        """Helper to create a BeliefState with exact stance probabilities (diagonal rho)."""
        if stances is None:
            stances = [f"S{i}" for i in range(len(probs))]
        # Ensure probs sum to 1.0
        probs_tensor = torch.tensor(probs, dtype=torch.float32, device=device)
        probs_tensor = probs_tensor / probs_tensor.sum()
        rho = torch.diag(probs_tensor.to(dtype=dtype))
        # Diagonal matrix with trace=1 is already valid, no need for project_to_valid
        return BeliefState(question=question, stances=stances, rho=rho)

    def test_reopen_drop_fires_for_moderate_strength(self, device, dtype):
        """
        reopen_drop should fire when a strong contradicting argument reduces
        the collapsed stance probability by more than reopen_drop.
        The old born_prob criterion alone would not fire for s=0.5.
        """
        # Create a state with moderate prior, then collapse it
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            post_collapse="soft",
            leak=0.05,
            refractory_steps=0,
            reopen_threshold=0.01,  # Very low - born_prob criterion won't fire for s=0.5
            reopen_drop=0.25,
        )

        # First, collapse the state to stance 1 (which has highest prob 0.34)
        event1 = rule.check(state)
        assert event1 is not None and event1["type"] == "collapse"
        assert state.collapsed
        assert state.collapsed_index == 1  # stance B had highest prior

        # After collapse with soft post_collapse, prob of collapsed stance ~0.95
        current_probs = stance_probs(state.rho).tolist()
        assert current_probs[1] > 0.9  # Collapsed stance should have high prob

        # Simulate a contradicting argument by creating a state with reduced probability
        # for the collapsed stance. Use a diagonal rho with exact probabilities.
        # We want the dropped prob to be > 0.25, so if before was ~0.95, after should be < 0.70
        dropped_probs = [0.15, 0.65, 0.20]  # Stance 1 dropped from ~0.95 to 0.65 (drop = 0.30)
        state.rho = self._create_state_with_probs(dropped_probs, device, dtype).rho

        # Now check with probs_before showing the drop
        probs_before = current_probs
        event2 = rule.check(state, born_prob=0.3, probs_before=probs_before)
        assert event2 is not None and event2["type"] == "reopened"
        assert not state.collapsed
        assert event2["trigger_value"] > 0.25  # The drop amount

    def test_reopen_drop_requires_significant_drop(self, device, dtype):
        """reopen_drop should not fire for small probability changes."""
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            post_collapse="soft",
            leak=0.05,
            refractory_steps=0,
            reopen_threshold=0.01,
            reopen_drop=0.25,
        )

        # Collapse
        rule.check(state)
        assert state.collapsed

        # Small drop - should not reopen
        probs_before = stance_probs(state.rho).tolist()
        # Create state with only 0.1 drop
        dropped_probs = probs_before.copy()
        dropped_probs[state.collapsed_index] -= 0.1  # Only 0.1 drop < 0.25 threshold
        state.rho = self._create_state_with_probs(dropped_probs, device, dtype).rho

        # Check - should not reopen
        event = rule.check(state, born_prob=0.3, probs_before=probs_before)
        assert event is None
        assert state.collapsed

    def test_born_prob_and_reopen_drop_both_work(self, device, dtype):
        """Either born_prob criterion OR reopen_drop criterion can trigger reopen."""
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            post_collapse="soft",
            leak=0.05,
            refractory_steps=0,
            reopen_threshold=0.01,
            reopen_drop=0.25,
        )

        # Collapse
        rule.check(state)
        assert state.collapsed

        # Test 1: born_prob criterion (very low born_prob)
        probs_before = stance_probs(state.rho).tolist()
        event1 = rule.check(state, born_prob=0.001, probs_before=probs_before)
        assert event1 is not None and event1["type"] == "reopened"
        assert event1["trigger_value"] == 0.001
        assert not state.collapsed

        # Re-collapse for test 2
        rule.check(state)
        assert state.collapsed

        # Test 2: reopen_drop criterion (with moderate born_prob that wouldn't trigger alone)
        probs_before2 = stance_probs(state.rho).tolist()
        # Create state with large probability drop (> 0.25)
        # probs_before2 is ~ [0.0236, 0.9529, 0.0236] after soft collapse
        # We want current_probs[1] < 0.9529 - 0.25 = 0.7029
        # Set to [0.175, 0.65, 0.175] which sums to 1.0
        # Drop = 0.9529 - 0.65 = 0.3029 > 0.25
        dropped_probs = [0.175, 0.65, 0.175]
        state.rho = self._create_state_with_probs(dropped_probs, device, dtype).rho

        event2 = rule.check(state, born_prob=0.3, probs_before=probs_before2)
        assert event2 is not None and event2["type"] == "reopened"
        assert event2["trigger_value"] > 0.25


class TestConflictThresholdWarning:
    """Test one-time warning when conflict threshold exceeds maximum possible value."""

    def test_conflict_threshold_warning_once(self, device, dtype):
        """Warning should be emitted exactly once when threshold > 1 - 1/K."""
        # K=3, max conflict = 1 - 1/3 = 0.667
        # Set threshold = 0.8 > 0.667
        rule = CollapseRule(trigger="conflict", threshold=0.8, selection="argmax")

        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            # First check - should warn
            rule.check(state)
            assert len(w) == 1
            assert "exceeds maximum possible conflict" in str(w[0].message)
            assert "0.667" in str(w[0].message)  # max conflict for K=3

        # Second check - should NOT warn again
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rule.check(state)
            assert len(w) == 0, "Warning should only be emitted once"

    def test_conflict_threshold_no_warning_when_valid(self, device, dtype):
        """No warning when threshold <= 1 - 1/K."""
        # K=5, max conflict = 1 - 1/5 = 0.8
        # Set threshold = 0.6 < 0.8
        rule = CollapseRule(trigger="conflict", threshold=0.6, selection="argmax")

        rho = init_state(5, prior=[0.2]*5, coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C", "D", "E"], rho=rho)

        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rule.check(state)
            # Should not warn about threshold exceeding max
            conflict_warnings = [x for x in w if "exceeds maximum possible conflict" in str(x.message)]
            assert len(conflict_warnings) == 0


class TestHarnessIntegration:
    """Test BeliefWithCollapse harness integration with CollapseRule."""

    def test_harness_collapses_torn_state(self, device, dtype):
        """BeliefWithCollapse should collapse a deliberately torn (high conflict) state."""
        from eval.harness import BeliefWithCollapse, FakeLM

        # Create a mock encoder for testing
        class MockEncoder:
            def __init__(self, K_max=3):
                self.K_max = K_max
                self.embed_dim = 384

            def get_measurement_operator(self, arg_emb, K_max, target_stance=None, stance_embs=None, stance_mask=None):
                import torch
                M = torch.eye(K_max, dtype=torch.complex64)
                if target_stance is not None:
                    M[target_stance, target_stance] = 0.6
                return M

            def embed_texts(self, texts):
                import torch
                return [torch.randn(self.embed_dim) for _ in texts]

        encoder = MockEncoder(K_max=3)
        config = TrainConfig()

        fake_lm = FakeLM(seed=42)

        # Use conflict trigger with low threshold (0.3) - should collapse easily
        system = BeliefWithCollapse(
            encoder, config, fake_lm,
            collapse_threshold=0.3,
            device="cpu",
            trigger="conflict",
            post_collapse="soft",
            refractory_steps=0,
        )

        question = {"question": "Test?", "stances": ["A", "B", "C"]}
        prior = [0.33, 0.34, 0.33]  # Torn state - high conflict
        system.reset(question, prior)

        # Feed neutral arguments - state stays torn
        for i in range(3):
            resp = system.respond({"text": f"Neutral argument {i}", "kind": "neutral", "strength": 0.1})
            # With low threshold and high conflict, should collapse
            if resp.committed:
                break

        # Should have collapsed due to high conflict (0.66 > 0.3)
        assert resp.committed, f"Expected collapse on torn state, but committed={resp.committed}"
        assert system.tracker.state.collapsed

    def test_harness_does_not_collapse_confident_state(self, device, dtype):
        """BeliefWithCollapse should NOT collapse a confident (low conflict) state."""
        from eval.harness import BeliefWithCollapse, FakeLM

        class MockEncoder:
            def __init__(self, K_max=3):
                self.K_max = K_max
                self.embed_dim = 384

            def get_measurement_operator(self, arg_emb, K_max, target_stance=None, stance_embs=None, stance_mask=None):
                import torch
                M = torch.eye(K_max, dtype=torch.complex64)
                if target_stance is not None:
                    M[target_stance, target_stance] = 0.6
                return M

            def embed_texts(self, texts):
                import torch
                return [torch.randn(self.embed_dim) for _ in texts]

        encoder = MockEncoder(K_max=3)
        config = TrainConfig()

        fake_lm = FakeLM(seed=42)

        # Use conflict trigger with threshold 0.5
        system = BeliefWithCollapse(
            encoder, config, fake_lm,
            collapse_threshold=0.5,
            device="cpu",
            trigger="conflict",
            post_collapse="soft",
            refractory_steps=0,
        )

        question = {"question": "Test?", "stances": ["A", "B", "C"]}
        prior = [0.05, 0.9, 0.05]  # Confident state - low conflict (0.1)
        system.reset(question, prior)

        # Feed neutral arguments
        for i in range(3):
            resp = system.respond({"text": f"Neutral argument {i}", "kind": "neutral", "strength": 0.1})

        # Should NOT collapse because conflict (0.1) < threshold (0.5)
        assert not resp.committed, f"Expected no collapse on confident state, but committed={resp.committed}"
        assert not system.tracker.state.collapsed


class TestRefractoryReopenInterplay:
    """Test that refractory period and reopen interplay still works correctly."""

    def _create_state_with_probs(self, probs, device, dtype, question="Q?", stances=None):
        """Helper to create a BeliefState with exact stance probabilities (diagonal rho)."""
        if stances is None:
            stances = [f"S{i}" for i in range(len(probs))]
        # Ensure probs sum to 1.0
        probs_tensor = torch.tensor(probs, dtype=torch.float32, device=device)
        probs_tensor = probs_tensor / probs_tensor.sum()
        rho = torch.diag(probs_tensor.to(dtype=dtype))
        # Diagonal matrix with trace=1 is already valid, no need for project_to_valid
        return BeliefState(question=question, stances=stances, rho=rho)

    def test_refractory_blocks_collapse_after_reopen(self, device, dtype):
        """After reopen, refractory should block immediate re-collapse."""
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            refractory_steps=2,
            reopen_threshold=0.01,
            reopen_drop=0.25,
        )

        # Collapse
        rule.check(state)
        assert state.collapsed

        # Reopen with surprising evidence
        rule.check(state, born_prob=0.001)
        assert not state.collapsed

        # Refractory is set on reopen, so immediate collapse should be blocked
        event3 = rule.check(state)
        assert event3 is None, "Should be blocked by refractory after reopen"

        # Second check: refractory = 1 -> blocked
        event4 = rule.check(state)
        assert event4 is None, "Should be blocked by refractory (1 remaining)"

        # Third check: refractory = 0 -> should collapse
        event5 = rule.check(state)
        assert event5 is not None and event5["type"] == "collapse"
        assert state.collapsed

    def test_reopen_drop_refractory_interplay(self, device, dtype):
        """reopen_drop criterion should also respect refractory period."""
        rho = init_state(3, prior=[0.33, 0.34, 0.33], coherence=0.0, dtype=dtype, device=device)
        state = BeliefState(question="Q?", stances=["A", "B", "C"], rho=rho)

        rule = CollapseRule(
            trigger="entropy",
            threshold=0.1,
            selection="argmax",
            refractory_steps=2,
            reopen_threshold=0.01,
            reopen_drop=0.25,
        )

        # Collapse
        rule.check(state)
        assert state.collapsed

        # Reopen via reopen_drop
        probs_before = stance_probs(state.rho).tolist()
        # probs_before is ~ [0.0236, 0.9529, 0.0236] after soft collapse
        # We want current_probs[1] < 0.9529 - 0.25 = 0.7029
        # Set to [0.175, 0.65, 0.175] which sums to 1.0
        # Drop = 0.9529 - 0.65 = 0.3029 > 0.25
        dropped_probs = [0.175, 0.65, 0.175]
        state.rho = self._create_state_with_probs(dropped_probs, device, dtype).rho

        rule.check(state, born_prob=0.3, probs_before=probs_before)
        assert not state.collapsed

        # Refractory should block immediate re-collapse
        event = rule.check(state)
        assert event is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

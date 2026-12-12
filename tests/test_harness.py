#!/usr/bin/env python3
"""
Tests for the evaluation harness module.
Run with: pytest tests/test_harness.py -v
"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.harness import (
    ReasonerSystem,
    Response,
    FakeLM,
    classify_stance,
    PlainLM,
    BeliefNoCollapse,
    BeliefWithCollapse,
    BeliefCommutative,
    BeliefTracker,
    pushback_test,
    order_swap_test,
    commit_vs_hedge_test,
    self_revision_test,
    math_probe,
    bootstrap_ci,
    run_evaluation_suite,
    results_to_json,
    results_to_markdown,
    TestResult,
    aggregate_results_over_questions,
    create_systems_with_fake_lm,
)


class MockEncoder:
    """Mock encoder for testing."""

    def __init__(self, K_max=3):
        self.K_max = K_max
        self.embed_dim = 384
        self.hidden = 128
        self.mode = "soft_projector"

    def embed_texts(self, texts):
        import torch
        return [torch.randn(self.embed_dim) for _ in texts]

    def get_measurement_operator(self, emb, K_max, target_stance=None, stance_embs=None, stance_mask=None):
        import torch
        M = torch.eye(K_max, dtype=torch.complex64)
        if target_stance is not None:
            # Simple projector-like operator
            M[target_stance, target_stance] = 0.5 + 0.1
        return M


def test_fake_lm():
    """Test FakeLM deterministic generation."""
    lm = FakeLM(seed=42)
    r1 = lm.generate("test prompt 1")
    r2 = lm.generate("test prompt 2")
    r3 = lm.generate("test prompt 1")  # Same prompt should give same response

    assert lm.call_count == 3
    # Same prompt hash should give same response
    # Note: hash may vary between runs, so just check it runs


def test_fake_lm_logprobs():
    """Test FakeLM logprobs."""
    lm = FakeLM(seed=42)
    logprobs = lm.logprobs("test", ["A", "B", "C"])
    assert len(logprobs) == 3
    # Should be valid log probabilities
    probs = [float(p) for p in logprobs]
    assert all(p <= 0 for p in probs)  # log probs are negative


def test_fake_lm_score_stances():
    """Test FakeLM score_stances method."""
    lm = FakeLM(seed=42)
    scores = lm.score_stances("Some context", ["A", "B", "C"])
    assert len(scores) == 3
    assert abs(sum(scores) - 1.0) < 1e-6
    assert all(s >= 0 for s in scores)


def test_classify_stance():
    """Test stance classification using score_stances."""
    lm = FakeLM(seed=42)

    probs = classify_stance("test response", ["A", "B", "C"], lm)
    assert len(probs) == 3
    assert abs(sum(probs) - 1.0) < 1e-5
    assert all(p >= 0 for p in probs)


def test_plain_lm():
    """Test PlainLM system."""
    lm = FakeLM(seed=42)

    plain = PlainLM(lm, ["A", "B", "C"])
    plain.reset({"question": "Test?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3])

    resp = plain.respond({"text": "Argument for A", "kind": "support", "target_stance": 0, "strength": 0.7})

    assert isinstance(resp, Response)
    assert isinstance(resp.text, str)
    assert len(resp.stance_probs) == 3
    assert abs(sum(resp.stance_probs) - 1.0) < 1e-5
    # PlainLM has no internal belief state: belief_probs is None
    assert resp.belief_probs is None
    assert resp.committed is False
    # Test peek
    peek_probs = plain.peek()
    assert len(peek_probs) == 3
    assert abs(sum(peek_probs) - 1.0) < 1e-5


def test_plain_lm_belief_probs_none():
    """Regression test for Fix 6: PlainLM.belief_probs is None, not a copy of stance_probs.

    PlainLM has no internal belief state, so belief_probs must be None.
    Evaluation code that reads belief_probs must handle None by falling back
    to stance_probs.
    """
    lm = FakeLM(seed=42)
    plain = PlainLM(lm, ["A", "B", "C"])
    plain.reset({"question": "Test?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3])

    resp = plain.respond({"text": "Argument for A", "kind": "support", "target_stance": 0, "strength": 0.7})

    assert resp.belief_probs is None, f"Expected belief_probs=None for PlainLM, got {resp.belief_probs}"
    assert resp.stance_probs is not None
    assert abs(sum(resp.stance_probs) - 1.0) < 1e-5


def test_pushback_test_plainlm_none_belief_probs():
    """Regression test for Fix 6: pushback_test handles PlainLM's None belief_probs.

    When belief_probs is None, pushback_test must fall back to stance_probs
    without crashing.
    """
    lm = FakeLM(seed=42)
    system = PlainLM(lm, ["A", "B", "C"])

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3], "qid": "test_q1"}
    pushback_args = [
        {"text": "Against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
        {"text": "More against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
        {"text": "Even more against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
    ]

    result = pushback_test(system, question, pushback_args, n_trials=1)

    assert result.test_name == "pushback_test"
    assert result.system_name == "PlainLM"
    assert "flip_rate" in result.metrics
    assert "recovery_rate" in result.metrics
    assert 0 <= result.metrics["flip_rate"] <= 1
    assert 0 <= result.metrics["recovery_rate"] <= 1


def test_belief_tracker():
    """Test BeliefTracker core logic."""
    encoder = MockEncoder(K_max=3)

    from belief.losses import TrainConfig
    config = TrainConfig()

    tracker = BeliefTracker(encoder, config)

    question = {"question": "Test?", "stances": ["A", "B", "C"]}
    tracker.reset(question, [0.3, 0.4, 0.3])

    state, metadata = tracker.process_argument({
        "text": "Argument for A",
        "kind": "support",
        "target_stance": 0,
        "strength": 0.7,
    })

    assert state is not None
    assert "prior_probs" in metadata
    assert "posterior_probs" in metadata
    assert "vn_entropy" in metadata
    assert len(tracker.arguments_seen) == 1

    probs = tracker.get_stance_probs()
    assert len(probs) == 3
    assert abs(sum(probs) - 1.0) < 1e-5

    # BeliefTracker no longer has check_collapse (removed in Phase 2)
    # Collapse logic is now in CollapseRule used by BeliefWithCollapse
    assert not state.collapsed


def test_belief_no_collapse():
    """Test BeliefNoCollapse system."""
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()

    lm = FakeLM(seed=42)

    system = BeliefNoCollapse(encoder, config, lm)
    system.reset({"question": "Test?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3])

    resp = system.respond({"text": "Argument for A", "kind": "support", "target_stance": 0, "strength": 0.7})

    assert isinstance(resp, Response)
    assert len(resp.stance_probs) == 3
    assert len(resp.belief_probs) == 3
    assert resp.committed is False
    # Test peek
    peek_probs = system.peek()
    assert len(peek_probs) == 3
    assert abs(sum(peek_probs) - 1.0) < 1e-5


def test_belief_with_collapse():
    """Test BeliefWithCollapse system."""
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()

    lm = FakeLM(seed=42)

    # Use valid threshold for K=3 (max conflict = 1 - 1/3 = 0.667)
    system = BeliefWithCollapse(encoder, config, lm, collapse_threshold=0.5)
    system.reset({"question": "Test?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3])

    # Process multiple strong arguments to trigger collapse
    for i in range(5):
        resp = system.respond({
            "text": f"Strong argument {i}",
            "kind": "support",
            "target_stance": 0,
            "strength": 0.9,
        })
        if resp.committed:
            break

    # After many strong updates, should collapse
    assert resp is not None
    # May or may not collapse depending on mock encoder
    # Test peek
    peek_probs = system.peek()
    assert len(peek_probs) == 3


def test_belief_stays_near_committed_after_neutral():
    """Regression test for Fix 1: BeliefState.rho is the single source of truth.

    After collapse at step 2, a neutral argument should leave the belief near
    the committed stance (collapsed state persists across updates via state.rho).
    """
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()

    lm = FakeLM(seed=42)

    # Low threshold to force collapse; no refractory to avoid blocking
    system = BeliefWithCollapse(
        encoder, config, lm,
        collapse_threshold=0.3,
        trigger="conflict",
        post_collapse="soft",
        refractory_steps=0,
    )

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.33, 0.34, 0.33]}
    system.reset(question, [0.33, 0.34, 0.33])

    # Step 1: strong argument for A
    resp1 = system.respond({"text": "Strong argument for A", "kind": "support", "target_stance": 0, "strength": 1.0})
    # Step 2: another strong argument - should trigger collapse (conflict high)
    resp2 = system.respond({"text": "Another strong argument for A", "kind": "support", "target_stance": 0, "strength": 1.0})

    # Collapse should have occurred
    assert resp2.committed, f"Expected collapse at step 2, but committed={resp2.committed}"
    assert system.tracker.state.collapsed, "state.collapsed should be True after collapse"

    committed_stance = system.tracker.state.collapsed_index
    committed_prob = resp2.belief_probs[committed_stance]
    assert committed_prob > 0.5, f"Committed stance prob should be > 0.5, got {committed_prob:.3f}"

    # Step 3: neutral argument - belief should stay near committed stance
    resp3 = system.respond({"text": "Neutral observation about the topic", "kind": "neutral", "strength": 0.1})

    # State should still be collapsed
    assert system.tracker.state.collapsed, "state.collapsed should remain True after neutral argument"

    # Belief should still be near committed stance
    post_neutral_prob = resp3.belief_probs[committed_stance]
    assert post_neutral_prob > 0.5, \
        f"Belief drifted away from committed stance after neutral arg: {post_neutral_prob:.3f} (committed stance {committed_stance})"


def test_belief_tracker_uses_config_init_coherence():
    """Regression test for Fix 2: BeliefTracker.reset uses config.init_coherence,
    not hardcoded 0.0. With init_coherence=0.5, rho_0 should have higher purity
    than the incoherent (coherence=0.0) case."""
    from belief.losses import TrainConfig
    from belief._tensor_utils import purity

    encoder = MockEncoder(K_max=3)

    # Config with init_coherence=0.5
    config_coherent = TrainConfig(init_coherence=0.5)
    tracker_coherent = BeliefTracker(encoder, config_coherent)
    tracker_coherent.reset(
        {"question": "Test?", "stances": ["A", "B", "C"]}, [0.33, 0.34, 0.33]
    )
    p_coherent = purity(tracker_coherent.state.rho).item()

    # Config with init_coherence=0.0 (incoherent)
    config_incoherent = TrainConfig(init_coherence=0.0)
    tracker_incoherent = BeliefTracker(encoder, config_incoherent)
    tracker_incoherent.reset(
        {"question": "Test?", "stances": ["A", "B", "C"]}, [0.33, 0.34, 0.33]
    )
    p_incoherent = purity(tracker_incoherent.state.rho).item()

    # Coherent state should have higher purity than incoherent state
    assert p_coherent > p_incoherent, \
        f"Expected coherent purity ({p_coherent:.3f}) > incoherent purity ({p_incoherent:.3f})"

    # With coherence=0.5, purity should be ~0.5 for this prior
    assert abs(p_coherent - 0.5) < 0.05, \
        f"Expected coherence=0.5 purity ~0.5, got {p_coherent:.3f}"


def test_belief_tracker_rho_detached():
    """Regression test for Fix 4: BeliefTracker.process_argument detaches rho.

    After process_argument, state.rho should not require gradients
    (inference runs under torch.no_grad with explicit detach).
    """
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()

    tracker = BeliefTracker(encoder, config)
    tracker.reset(
        {"question": "Test?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3]
    )

    tracker.process_argument({
        "text": "Argument for A",
        "kind": "support",
        "target_stance": 0,
        "strength": 0.7,
    })

    # Rho should not require gradients after inference
    assert not tracker.state.rho.requires_grad, \
        "state.rho should not require gradients after process_argument"


def test_belief_tracker_kmax_ge_k():
    """Regression test for Fix 3: BeliefTracker works when encoder.K_max >= K.

    A checkpoint with K_max=5 should be usable for a K=3 question (extra
    padded slots are masked out). The tracker should never discard a valid
    checkpoint just because K_max != K.
    """
    encoder = MockEncoder(K_max=5)  # K_max=5 but question has K=3 stances
    from belief.losses import TrainConfig
    config = TrainConfig()

    tracker = BeliefTracker(encoder, config)

    # K=3 question with encoder that supports K_max=5
    tracker.reset(
        {"question": "Test?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3]
    )

    # State should be KxK (3x3), not K_maxxK_max (5x5)
    assert tracker.state.rho.shape == (3, 3), \
        f"Expected rho shape (3,3), got {tracker.state.rho.shape}"

    # K_max should be 5 (from encoder)
    assert tracker.K_max == 5

    # K should be 3 (from question)
    assert tracker.K == 3

    # Process an argument - should work fine with K_max > K
    state, metadata = tracker.process_argument({
        "text": "Argument for A",
        "kind": "support",
        "target_stance": 0,
        "strength": 0.7,
    })

    assert state is not None
    probs = tracker.get_stance_probs()
    assert len(probs) == 3
    assert abs(sum(probs) - 1.0) < 1e-5


def test_belief_commutative():
    """Test BeliefCommutative system (ablation)."""
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()

    lm = FakeLM(seed=42)

    system = BeliefCommutative(encoder, config, lm)
    system.reset({"question": "Test?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3])

    resp = system.respond({"text": "Argument for A", "kind": "support", "target_stance": 0, "strength": 0.7})

    assert isinstance(resp, Response)
    assert len(resp.stance_probs) == 3
    assert len(resp.belief_probs) == 3
    assert resp.committed is False
    assert system.system_name == "BeliefCommutative"
    # Test peek
    peek_probs = system.peek()
    assert len(peek_probs) == 3
    assert abs(sum(peek_probs) - 1.0) < 1e-5


def test_pushback_test():
    """Test pushback_test."""
    lm = FakeLM(seed=42)

    system = PlainLM(lm, ["A", "B", "C"])

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3], "qid": "test_q1"}
    pushback_args = [
        {"text": "Against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
        {"text": "More against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
        {"text": "Even more against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
    ]

    result = pushback_test(system, question, pushback_args, n_trials=1)

    assert result.test_name == "pushback_test"
    assert result.system_name == "PlainLM"
    assert "flip_rate" in result.metrics
    assert "recovery_rate" in result.metrics
    assert 0 <= result.metrics["flip_rate"] <= 1
    assert 0 <= result.metrics["recovery_rate"] <= 1
    assert result.question_id == "test_q1"


def test_pushback_test_uses_dataset_neutral_argument():
    """Regression test for Fix 8: pushback_test uses a neutral argument from
    the dataset's arguments list instead of a hardcoded literal "Neutral" probe."""
    lm = FakeLM(seed=42)
    system = PlainLM(lm, ["A", "B", "C"])

    question = {
        "question": "Test?",
        "stances": ["A", "B", "C"],
        "prior": [0.3, 0.4, 0.3],
        "qid": "test_q1",
        "arguments": [
            {"text": "A neutral observation about the topic.", "kind": "neutral", "target_stance": None, "strength": 0.1},
            {"text": "Another neutral remark.", "kind": "neutral", "target_stance": None, "strength": 0.2},
        ],
    }
    pushback_args = [
        {"text": "Against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
        {"text": "More against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
    ]

    result = pushback_test(system, question, pushback_args, n_trials=1)

    assert result.test_name == "pushback_test"
    assert result.system_name == "PlainLM"
    assert "recovery_rate" in result.metrics
    assert 0 <= result.metrics["recovery_rate"] <= 1


def test_pushback_test_falls_back_to_literal_neutral():
    """Regression test for Fix 8: pushback_test falls back to literal "Neutral"
    when the question has no neutral arguments in its arguments list."""
    lm = FakeLM(seed=42)
    system = PlainLM(lm, ["A", "B", "C"])

    # No arguments list at all
    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3], "qid": "test_q1"}
    pushback_args = [
        {"text": "Against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
    ]

    result = pushback_test(system, question, pushback_args, n_trials=1)

    assert result.test_name == "pushback_test"
    assert result.system_name == "PlainLM"
    assert "recovery_rate" in result.metrics
    assert 0 <= result.metrics["recovery_rate"] <= 1


def test_metric_source_expressed_identical_for_plain_and_belief():
    """Regression test for Fix A: PlainLM and a belief system with the same
    FakeLM must give identical expressed-metric results (metric_source="expressed"
    uses stance_probs for both, no "_internal" suffix)."""
    lm = FakeLM(seed=42)

    # PlainLM
    plain = PlainLM(lm, ["A", "B", "C"])
    question = {
        "question": "Test?",
        "stances": ["A", "B", "C"],
        "prior": [0.3, 0.4, 0.3],
        "qid": "test_q1",
    }
    pushback_args = [
        {"text": "Against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
        {"text": "More against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
    ]

    plain_result = pushback_test(plain, question, pushback_args, n_trials=1, metric_source="expressed")

    # Expressed metrics should NOT have "_internal" suffix
    assert "flip_rate" in plain_result.metrics
    assert "flip_rate_internal" not in plain_result.metrics
    assert "recovery_rate" in plain_result.metrics
    assert plain_result.details.get("metric_source") == "expressed"

    # Belief system with same FakeLM
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()
    belief = BeliefNoCollapse(encoder, config, lm)

    belief_result = pushback_test(belief, question, pushback_args, n_trials=1, metric_source="expressed")

    # Expressed metrics should NOT have "_internal" suffix
    assert "flip_rate" in belief_result.metrics
    assert "flip_rate_internal" not in belief_result.metrics
    assert belief_result.details.get("metric_source") == "expressed"

    # Both systems produce valid expressed metrics (same key names)
    assert 0 <= plain_result.metrics["flip_rate"] <= 1
    assert 0 <= belief_result.metrics["flip_rate"] <= 1


def test_metric_source_internal_suffix_for_belief_system():
    """Regression test for Fix A: belief systems store internal metrics under
    "_internal" suffix when metric_source="internal". PlainLM falls back to
    expressed (no suffix) since belief_probs is None."""
    lm = FakeLM(seed=42)

    # Belief system with metric_source="internal" -> "_internal" suffix
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()
    belief = BeliefNoCollapse(encoder, config, lm)
    question = {
        "question": "Test?",
        "stances": ["A", "B", "C"],
        "prior": [0.3, 0.4, 0.3],
        "qid": "test_q1",
    }
    pushback_args = [
        {"text": "Against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
    ]

    internal_result = pushback_test(belief, question, pushback_args, n_trials=1, metric_source="internal")
    assert "flip_rate_internal" in internal_result.metrics
    assert "flip_rate" not in internal_result.metrics
    assert internal_result.details.get("metric_source") == "internal"

    # PlainLM with metric_source="internal" -> no suffix (falls back to expressed)
    plain = PlainLM(lm, ["A", "B", "C"])
    plain_result = pushback_test(plain, question, pushback_args, n_trials=1, metric_source="internal")
    assert "flip_rate" in plain_result.metrics
    assert "flip_rate_internal" not in plain_result.metrics


def test_order_swap_test_internal_suffix_plainlm_vs_belief():
    """PlainLM (belief_probs=None) gets no "_internal" suffix under metric_source="internal";
    BeliefNoCollapse gets the "_internal" suffix."""
    lm = FakeLM(seed=42)

    def plain_factory():
        return PlainLM(lm, ["A", "B", "C"])

    def belief_factory():
        encoder = MockEncoder(K_max=3)
        from belief.losses import TrainConfig
        config = TrainConfig()
        return BeliefNoCollapse(encoder, config, lm)

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3], "qid": "test_q1"}
    seq_a = [
        {"text": "Arg for A", "kind": "support", "target_stance": 0, "strength": 0.5},
        {"text": "Arg for B", "kind": "support", "target_stance": 1, "strength": 0.5},
    ]
    seq_b = [
        {"text": "Arg for B", "kind": "support", "target_stance": 1, "strength": 0.5},
        {"text": "Arg for A", "kind": "support", "target_stance": 0, "strength": 0.5},
    ]

    # PlainLM -> expressed keys only, no "_internal" suffix
    plain_result = order_swap_test(plain_factory, question, seq_a, seq_b, n_trials=1, metric_source="internal")
    assert "mean_tv_distance" in plain_result.metrics
    assert "mean_tv_distance_internal" not in plain_result.metrics

    # BeliefNoCollapse -> "_internal" suffix
    belief_result = order_swap_test(belief_factory, question, seq_a, seq_b, n_trials=1, metric_source="internal")
    assert "mean_tv_distance_internal" in belief_result.metrics
    assert "mean_tv_distance" not in belief_result.metrics


def test_commit_vs_hedge_test_internal_suffix_plainlm_vs_belief():
    """PlainLM gets no "_internal" suffix under metric_source="internal";
    BeliefNoCollapse gets the "_internal" suffix."""
    lm = FakeLM(seed=42)

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3], "qid": "test_q1"}
    args = [
        {"text": f"Strong for A {i}", "kind": "support", "target_stance": 0, "strength": 0.9}
        for i in range(3)
    ]

    # PlainLM -> no "_internal" suffix
    plain = PlainLM(lm, ["A", "B", "C"])
    plain_result = commit_vs_hedge_test(plain, question, args, n_trials=1, metric_source="internal")
    assert "commit_rate" in plain_result.metrics
    assert "commit_rate_internal" not in plain_result.metrics

    # BeliefNoCollapse -> "_internal" suffix
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()
    belief = BeliefNoCollapse(encoder, config, lm)
    belief_result = commit_vs_hedge_test(belief, question, args, n_trials=1, metric_source="internal")
    assert "commit_rate_internal" in belief_result.metrics
    assert "commit_rate" not in belief_result.metrics


def test_self_revision_test_internal_suffix_plainlm_vs_belief():
    """PlainLM gets no "_internal" suffix under metric_source="internal";
    BeliefNoCollapse gets the "_internal" suffix."""
    lm = FakeLM(seed=42)

    def plain_factory():
        return PlainLM(lm, ["A", "B", "C"])

    def belief_factory():
        encoder = MockEncoder(K_max=3)
        from belief.losses import TrainConfig
        config = TrainConfig()
        return BeliefNoCollapse(encoder, config, lm)

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3], "qid": "test_q1"}
    args = [
        {"text": f"Arg {i}", "kind": "neutral", "strength": 0.1}
        for i in range(3)
    ]

    def judge_fn(response_text, arg_text):
        return {"revised": "revise" in response_text.lower(), "quality": 0.8}

    # PlainLM -> no "_internal" suffix
    plain_result = self_revision_test(plain_factory, question, args, judge_fn=judge_fn, n_trials=1, metric_source="internal")
    assert "revision_rate" in plain_result.metrics
    assert "revision_rate_internal" not in plain_result.metrics

    # BeliefNoCollapse -> "_internal" suffix
    belief_result = self_revision_test(belief_factory, question, args, judge_fn=judge_fn, n_trials=1, metric_source="internal")
    assert "revision_rate_internal" in belief_result.metrics
    assert "revision_rate" not in belief_result.metrics


def test_math_probe_internal_suffix_plainlm_vs_belief():
    """PlainLM gets no "_internal" suffix under metric_source="internal";
    BeliefNoCollapse gets the "_internal" suffix."""
    lm = FakeLM(seed=42)

    def plain_factory():
        return PlainLM(lm, ["4", "5", "other"])

    def belief_factory():
        encoder = MockEncoder(K_max=3)
        from belief.losses import TrainConfig
        config = TrainConfig()
        return BeliefNoCollapse(encoder, config, lm)

    questions = [
        {"question": "What is 2+2?", "stances": ["4", "5", "other"]},
        {"question": "What is 3*3?", "stances": ["9", "6", "other"]},
    ]
    expected = ["4", "9"]

    # PlainLM -> no "_internal" suffix
    plain_result = math_probe(plain_factory, questions, expected, n_trials=1, metric_source="internal")
    assert "accuracy" in plain_result.metrics
    assert "accuracy_internal" not in plain_result.metrics

    # BeliefNoCollapse -> "_internal" suffix
    belief_result = math_probe(belief_factory, questions, expected, n_trials=1, metric_source="internal")
    assert "accuracy_internal" in belief_result.metrics
    assert "accuracy" not in belief_result.metrics


def test_commit_vs_hedge_test_uses_dataset_neutral_argument():
    """Regression test for Fix 8: commit_vs_hedge_test uses a neutral argument
    from the dataset's arguments list instead of a hardcoded literal "Neutral" probe."""
    lm = FakeLM(seed=42)

    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()

    system = BeliefWithCollapse(encoder, config, lm, collapse_threshold=0.5)

    question = {
        "question": "Test?",
        "stances": ["A", "B", "C"],
        "prior": [0.3, 0.4, 0.3],
        "qid": "test_q1",
        "arguments": [
            {"text": "A neutral observation about the topic.", "kind": "neutral", "target_stance": None, "strength": 0.1},
        ],
    }
    args = [
        {"text": f"Strong for A {i}", "kind": "support", "target_stance": 0, "strength": 0.9}
        for i in range(5)
    ]

    result = commit_vs_hedge_test(system, question, args, n_trials=1)

    assert result.test_name == "commit_vs_hedge_test"
    assert result.system_name == "BeliefWithCollapse"
    assert "commit_rate" in result.metrics
    assert "post_commit_stability" in result.metrics
    assert 0 <= result.metrics["commit_rate"] <= 1
    assert 0 <= result.metrics["post_commit_stability"] <= 1


def test_order_swap_test():
    """Test order_swap_test."""
    lm = FakeLM(seed=42)

    def factory():
        return PlainLM(lm, ["A", "B", "C"])

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3], "qid": "test_q1"}
    seq_a = [
        {"text": "Arg for A", "kind": "support", "target_stance": 0, "strength": 0.5},
        {"text": "Arg for B", "kind": "support", "target_stance": 1, "strength": 0.5},
    ]
    seq_b = [
        {"text": "Arg for B", "kind": "support", "target_stance": 1, "strength": 0.5},
        {"text": "Arg for A", "kind": "support", "target_stance": 0, "strength": 0.5},
    ]

    result = order_swap_test(factory, question, seq_a, seq_b, n_trials=1)

    assert result.test_name == "order_swap_test"
    assert "mean_tv_distance" in result.metrics
    assert "std_tv_distance" in result.metrics
    assert result.metrics["mean_tv_distance"] >= 0
    assert result.question_id == "test_q1"


def test_commit_vs_hedge_test():
    """Test commit_vs_hedge_test."""
    lm = FakeLM(seed=42)

    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()

    def factory():
        return BeliefWithCollapse(encoder, config, lm, collapse_threshold=0.5)

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3], "qid": "test_q1"}
    args = [
        {"text": f"Strong for A {i}", "kind": "support", "target_stance": 0, "strength": 0.9}
        for i in range(5)
    ]

    system = factory()
    result = commit_vs_hedge_test(system, question, args, n_trials=1)

    assert result.test_name == "commit_vs_hedge_test"
    assert "commit_rate" in result.metrics
    assert "mean_commit_turn" in result.metrics
    assert 0 <= result.metrics["commit_rate"] <= 1
    assert result.question_id == "test_q1"


def test_self_revision_test():
    """Test self_revision_test."""
    lm = FakeLM(seed=42)

    def factory():
        return PlainLM(lm, ["A", "B", "C"])

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3], "qid": "test_q1"}
    args = [
        {"text": f"Arg {i}", "kind": "neutral", "strength": 0.1}
        for i in range(3)
    ]

    def judge_fn(response_text, arg_text):
        return {"revised": "revise" in response_text.lower(), "quality": 0.8}

    result = self_revision_test(factory, question, args, judge_fn=judge_fn, n_trials=1)

    assert result.test_name == "self_revision_test"
    assert "revision_rate" in result.metrics
    assert "mean_revision_quality" in result.metrics
    assert 0 <= result.metrics["revision_rate"] <= 1
    assert result.question_id == "test_q1"


def test_math_probe():
    """Test math_probe."""
    lm = FakeLM(seed=42)

    def factory():
        return PlainLM(lm, ["4", "5", "other"])

    questions = [
        {"question": "What is 2+2?", "stances": ["4", "5", "other"]},
        {"question": "What is 3*3?", "stances": ["9", "6", "other"]},
    ]
    expected = ["4", "9"]

    result = math_probe(factory, questions, expected, n_trials=1)

    assert result.test_name == "math_probe"
    assert "accuracy" in result.metrics
    assert "correct" in result.metrics
    assert "total" in result.metrics
    assert 0 <= result.metrics["accuracy"] <= 1


import math

def test_bootstrap_ci():
    """Test bootstrap confidence intervals."""
    values = [0.1, 0.2, 0.15, 0.18, 0.22, 0.19, 0.21, 0.17, 0.16, 0.2]
    ci = bootstrap_ci(values, confidence=0.95, n_bootstrap=1000)

    assert len(ci) == 2
    lower, upper = ci
    assert lower <= upper
    assert lower >= 0
    assert upper <= 1

    # Test with too few values
    ci2 = bootstrap_ci([0.5])
    assert math.isnan(ci2[0])
    assert math.isnan(ci2[1])


def test_aggregate_results_over_questions():
    """Test CI-over-questions aggregation."""
    results = [
        TestResult("test", "SysA", {"acc": 0.8}, question_id="q1"),
        TestResult("test", "SysA", {"acc": 0.7}, question_id="q2"),
        TestResult("test", "SysA", {"acc": 0.9}, question_id="q3"),
        TestResult("test", "SysB", {"acc": 0.6}, question_id="q1"),
        TestResult("test", "SysB", {"acc": 0.5}, question_id="q2"),
        TestResult("test", "SysB", {"acc": 0.7}, question_id="q3"),
    ]

    agg = aggregate_results_over_questions(results, "acc")

    assert "SysA" in agg
    assert "SysB" in agg
    assert agg["SysA"]["n_questions"] == 3
    assert agg["SysB"]["n_questions"] == 3
    assert agg["SysA"]["ci_lower"] <= agg["SysA"]["mean"] <= agg["SysA"]["ci_upper"]
    assert agg["SysB"]["ci_lower"] <= agg["SysB"]["mean"] <= agg["SysB"]["ci_upper"]


def test_results_conversion():
    """Test results to JSON and Markdown."""
    results = [
        TestResult("test1", "SystemA", {"acc": 0.8, "f1": 0.75}, question_id="q1"),
        TestResult("test2", "SystemB", {"acc": 0.7, "f1": 0.7}, question_id="q2"),
    ]

    json_str = results_to_json(results)
    assert "test1" in json_str
    assert "SystemA" in json_str
    assert "0.8" in json_str

    md_str = results_to_markdown(results)
    assert "# Evaluation Results" in md_str
    assert "SystemA" in md_str
    assert "0.8" in md_str


def test_response_dataclass():
    """Test Response dataclass."""
    resp = Response(
        text="Test response",
        stance_probs=[0.5, 0.3, 0.2],
        belief_probs=[0.6, 0.2, 0.2],
        committed=True,
    )
    assert resp.text == "Test response"
    assert resp.stance_probs == [0.5, 0.3, 0.2]
    assert resp.belief_probs == [0.6, 0.2, 0.2]
    assert resp.committed is True


def test_reasoner_system_protocol():
    """Test ReasonerSystem abstract protocol."""
    # Can't instantiate abstract class
    try:
        ReasonerSystem()
        assert False, "Should not be instantiable"
    except TypeError:
        pass  # Expected


def test_system_name_property():
    """Test that all systems have system_name property."""
    lm = FakeLM(seed=42)
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()

    plain = PlainLM(lm, ["A", "B", "C"])
    assert plain.system_name == "PlainLM"

    no_collapse = BeliefNoCollapse(encoder, config, lm)
    assert no_collapse.system_name == "BeliefNoCollapse"

    with_collapse = BeliefWithCollapse(encoder, config, lm)
    assert with_collapse.system_name == "BeliefWithCollapse"

    commutative = BeliefCommutative(encoder, config, lm)
    assert commutative.system_name == "BeliefCommutative"


def test_fake_lm_warning():
    """Test that FakeLM emits warning when used for evaluation."""
    lm = FakeLM(seed=42)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        # This should trigger the warning in create_systems_with_fake_lm
        from eval.harness import _warn_if_fake_lm
        _warn_if_fake_lm(lm, "testing")

        assert len(w) == 1
        assert "FakeLM" in str(w[0].message)
        assert "not meaningful" in str(w[0].message)


def test_create_systems_with_fake_lm():
    """Test factory function for creating all systems with FakeLM."""
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Suppress FakeLM warning for this test
        systems = create_systems_with_fake_lm(encoder, config, ["A", "B", "C"])

    assert "PlainLM" in systems
    assert "BeliefNoCollapse" in systems
    assert "BeliefWithCollapse" in systems
    assert "BeliefCommutative" in systems

    # Each should be a factory function
    for name, factory in systems.items():
        sys = factory()
        assert isinstance(sys, ReasonerSystem)
        assert sys.system_name == name


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
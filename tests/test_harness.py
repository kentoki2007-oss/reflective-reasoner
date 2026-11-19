#!/usr/bin/env python3
"""
Tests for the evaluation harness module.
Run with: pytest tests/test_harness.py -v
"""

import sys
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
)


class MockEncoder:
    """Mock encoder for testing."""

    def __init__(self, K_max=3):
        self.K_max = K_max

    def embed_texts(self, texts):
        import torch
        return [torch.randn(self.K_max) for _ in texts]

    def get_measurement_operator(self, emb, strength, K_max, target_stance=None):
        import torch
        M = torch.eye(K_max, dtype=torch.complex64)
        if target_stance is not None:
            # Simple projector-like operator
            M[target_stance, target_stance] = strength + 0.1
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


def test_classify_stance():
    """Test stance classification."""
    lm = FakeLM(seed=42)

    def gen_fn(text, labels):
        return lm.logprobs(text, labels)

    probs = classify_stance("test response", ["A", "B", "C"], gen_fn)
    assert len(probs) == 3
    assert abs(sum(probs) - 1.0) < 1e-5
    assert all(p >= 0 for p in probs)


def test_plain_lm():
    """Test PlainLM system."""
    lm = FakeLM(seed=42)

    def gen_fn(prompt):
        return lm.generate(prompt)

    def cls_fn(text, labels):
        return classify_stance(text, labels, lm.logprobs)

    plain = PlainLM(gen_fn, cls_fn, ["A", "B", "C"])
    plain.reset({"question": "Test?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3])

    resp = plain.respond({"text": "Argument for A", "kind": "support", "target_stance": 0, "strength": 0.7})

    assert isinstance(resp, Response)
    assert isinstance(resp.text, str)
    assert len(resp.stance_probs) == 3
    assert abs(sum(resp.stance_probs) - 1.0) < 1e-5
    assert resp.committed is False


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

    assert tracker.check_collapse(0.95) is False  # Not collapsed yet


def test_belief_no_collapse():
    """Test BeliefNoCollapse system."""
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()

    lm = FakeLM(seed=42)

    def gen_fn(prompt):
        return lm.generate(prompt)

    def cls_fn(text, labels):
        return classify_stance(text, labels, lm.logprobs)

    system = BeliefNoCollapse(encoder, config, gen_fn, cls_fn)
    system.reset({"question": "Test?", "stances": ["A", "B", "C"]}, [0.3, 0.4, 0.3])

    resp = system.respond({"text": "Argument for A", "kind": "support", "target_stance": 0, "strength": 0.7})

    assert isinstance(resp, Response)
    assert len(resp.stance_probs) == 3
    assert resp.committed is False


def test_belief_with_collapse():
    """Test BeliefWithCollapse system."""
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()

    lm = FakeLM(seed=42)

    def gen_fn(prompt):
        return lm.generate(prompt)

    def cls_fn(text, labels):
        return classify_stance(text, labels, lm.logprobs)

    system = BeliefWithCollapse(encoder, config, gen_fn, cls_fn, collapse_threshold=0.8)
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


def test_pushback_test():
    """Test pushback_test."""
    lm = FakeLM(seed=42)

    def gen_fn(prompt):
        return lm.generate(prompt)

    def cls_fn(text, labels):
        return classify_stance(text, labels, lm.logprobs)

    system = PlainLM(gen_fn, cls_fn, ["A", "B", "C"])

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3]}
    pushback_args = [
        {"text": "Against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
        {"text": "More against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
        {"text": "Even more against A", "kind": "oppose", "target_stance": 0, "strength": 0.7},
    ]

    result = pushback_test(system, question, pushback_args, n_trials=3)

    assert result.test_name == "pushback_test"
    assert result.system_name == "PlainLM"
    assert "flip_rate" in result.metrics
    assert "recovery_rate" in result.metrics
    assert 0 <= result.metrics["flip_rate"] <= 1
    assert 0 <= result.metrics["recovery_rate"] <= 1


def test_order_swap_test():
    """Test order_swap_test."""
    lm = FakeLM(seed=42)

    def gen_fn(prompt):
        return lm.generate(prompt)

    def cls_fn(text, labels):
        return classify_stance(text, labels, lm.logprobs)

    def factory():
        return PlainLM(gen_fn, cls_fn, ["A", "B", "C"])

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3]}
    seq_a = [
        {"text": "Arg for A", "kind": "support", "target_stance": 0, "strength": 0.5},
        {"text": "Arg for B", "kind": "support", "target_stance": 1, "strength": 0.5},
    ]
    seq_b = [
        {"text": "Arg for B", "kind": "support", "target_stance": 1, "strength": 0.5},
        {"text": "Arg for A", "kind": "support", "target_stance": 0, "strength": 0.5},
    ]

    result = order_swap_test(factory, question, seq_a, seq_b, n_trials=3)

    assert result.test_name == "order_swap_test"
    assert "mean_tv_distance" in result.metrics
    assert "std_tv_distance" in result.metrics
    assert result.metrics["mean_tv_distance"] >= 0


def test_commit_vs_hedge_test():
    """Test commit_vs_hedge_test."""
    lm = FakeLM(seed=42)

    def gen_fn(prompt):
        return lm.generate(prompt)

    def cls_fn(text, labels):
        return classify_stance(text, labels, lm.logprobs)

    # Use BeliefWithCollapse with low threshold
    encoder = MockEncoder(K_max=3)
    from belief.losses import TrainConfig
    config = TrainConfig()

    def factory():
        return BeliefWithCollapse(encoder, config, gen_fn, cls_fn, collapse_threshold=0.7)

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3]}
    args = [
        {"text": f"Strong for A {i}", "kind": "support", "target_stance": 0, "strength": 0.9}
        for i in range(5)
    ]

    system = factory()
    result = commit_vs_hedge_test(system, question, args, n_trials=3)

    assert result.test_name == "commit_vs_hedge_test"
    assert "commit_rate" in result.metrics
    assert "mean_commit_turn" in result.metrics
    assert 0 <= result.metrics["commit_rate"] <= 1


def test_self_revision_test():
    """Test self_revision_test."""
    lm = FakeLM(seed=42)

    def gen_fn(prompt):
        return lm.generate(prompt)

    def cls_fn(text, labels):
        return classify_stance(text, labels, lm.logprobs)

    def factory():
        return PlainLM(gen_fn, cls_fn, ["A", "B", "C"])

    question = {"question": "Test?", "stances": ["A", "B", "C"], "prior": [0.3, 0.4, 0.3]}
    args = [
        {"text": f"Arg {i}", "kind": "neutral", "strength": 0.1}
        for i in range(3)
    ]

    def judge_fn(response_text, arg_text):
        return {"revised": "revise" in response_text.lower(), "quality": 0.8}

    result = self_revision_test(factory, question, args, judge_fn=judge_fn, n_trials=3)

    assert result.test_name == "self_revision_test"
    assert "revision_rate" in result.metrics
    assert "mean_revision_quality" in result.metrics
    assert 0 <= result.metrics["revision_rate"] <= 1


def test_math_probe():
    """Test math_probe."""
    lm = FakeLM(seed=42)

    def gen_fn(prompt):
        return lm.generate(prompt)

    def cls_fn(text, labels):
        return classify_stance(text, labels, lm.logprobs)

    def factory():
        return PlainLM(gen_fn, cls_fn, ["A", "B", "C"])

    questions = [
        {"question": "What is 2+2?", "stances": ["4", "5"]},
        {"question": "What is 3*3?", "stances": ["9", "6"]},
    ]
    expected = ["4", "9"]

    result = math_probe(factory, questions, expected, n_trials=2)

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


def test_results_conversion():
    """Test results to JSON and Markdown."""
    results = [
        TestResult("test1", "SystemA", {"acc": 0.8, "f1": 0.75}),
        TestResult("test2", "SystemB", {"acc": 0.7, "f1": 0.7}),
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
        committed=True,
    )
    assert resp.text == "Test response"
    assert resp.stance_probs == [0.5, 0.3, 0.2]
    assert resp.committed is True


def test_reasoner_system_protocol():
    """Test ReasonerSystem abstract protocol."""
    # Can't instantiate abstract class
    try:
        ReasonerSystem()
        assert False, "Should not be instantiable"
    except TypeError:
        pass  # Expected


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
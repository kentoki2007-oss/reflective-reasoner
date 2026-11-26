#!/usr/bin/env python3
"""
Tests for the demo app.
Run with: pytest tests/test_demo.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Test imports work
def test_demo_imports():
    """Test that demo app imports work."""
    from demo.app import (
        DemoState,
        initialize_models,
        init_journal,
        create_system,
        load_question,
        process_argument,
        switch_system,
        update_collapse_threshold,
        run_pushback_test,
        run_order_swap_test,
        run_commit_vs_hedge_test,
        run_self_revision_test,
        run_math_probe,
        export_journal,
        load_preset,
    )
    print("All demo imports work!")


def test_demo_state():
    """Test DemoState initialization."""
    from demo.app import DemoState
    state = DemoState()
    assert state.encoder is None
    assert state.config is None
    assert state.journal is None
    assert state.session_id is None
    assert state.question_id is None
    assert state.current_question is None
    assert state.current_prior is None
    assert state.system is None
    assert state.system_type == "BeliefWithCollapse"
    assert state.history == []
    assert state.collapse_threshold == 0.95


def test_initialize_models():
    """Test model initialization."""
    from demo.app import demo, initialize_models

    initialize_models()

    assert demo.encoder is not None
    assert demo.config is not None
    assert demo.fake_lm is not None
    assert demo.gen_fn is not None
    assert demo.cls_fn is not None


def test_init_journal():
    """Test journal initialization."""
    from demo.app import demo, init_journal

    init_journal()

    assert demo.journal is not None
    assert demo.journal_db_path is not None
    assert "reflective_reasoner_demo" in demo.journal_db_path


def test_create_system():
    """Test system creation."""
    from demo.app import demo, initialize_models, create_system

    initialize_models()
    demo.current_question = {"question": "Test?", "stances": ["A", "B", "C"]}

    # Test PlainLM
    plain = create_system("PlainLM")
    assert plain is not None

    # Test BeliefNoCollapse
    belief_no_collapse = create_system("BeliefNoCollapse")
    assert belief_no_collapse is not None

    # Test BeliefWithCollapse
    belief_with_collapse = create_system("BeliefWithCollapse")
    assert belief_with_collapse is not None


def test_load_question():
    """Test loading a question."""
    from demo.app import demo, initialize_models, init_journal, load_question

    initialize_models()
    init_journal()

    result = load_question(
        "Test question?",
        "A, B, C",
        "0.3, 0.4, 0.3",
        "framing_first_last",
        "hand"
    )

    assert len(result) == 7
    assert "Test question?" in result[0]
    assert demo.current_question is not None
    assert demo.current_prior is not None
    assert demo.session_id is not None
    assert demo.question_id is not None
    assert demo.system is not None


def test_process_argument():
    """Test processing an argument."""
    from demo.app import demo, initialize_models, init_journal, load_question, process_argument

    initialize_models()
    init_journal()
    load_question("Test?", "A, B, C", "0.3, 0.4, 0.3", "framing_first_last", "hand")

    result = process_argument("Argument for A", "support", 0, 0.7)

    assert len(result) == 4
    assert demo.history is not None
    assert len(demo.history) == 1


def test_switch_system():
    """Test switching systems."""
    from demo.app import demo, initialize_models, init_journal, load_question, switch_system

    initialize_models()
    init_journal()
    load_question("Test?", "A, B, C", "0.3, 0.4, 0.3", "framing_first_last", "hand")

    # Switch to PlainLM
    result = switch_system("PlainLM")
    assert demo.system_type == "PlainLM"
    assert "PlainLM" in result[2]

    # Switch to BeliefNoCollapse
    result = switch_system("BeliefNoCollapse")
    assert demo.system_type == "BeliefNoCollapse"

    # Switch to BeliefWithCollapse
    result = switch_system("BeliefWithCollapse")
    assert demo.system_type == "BeliefWithCollapse"


def test_update_collapse_threshold():
    """Test updating collapse threshold."""
    from demo.app import demo, update_collapse_threshold

    result = update_collapse_threshold(0.9)
    assert demo.collapse_threshold == 0.9
    assert "0.90" in result


def test_evaluation_tests():
    """Test running evaluation tests."""
    from demo.app import demo, initialize_models, init_journal, load_question
    from demo.app import (
        run_pushback_test, run_order_swap_test,
        run_commit_vs_hedge_test, run_self_revision_test, run_math_probe
    )

    initialize_models()
    init_journal()
    load_question("Test?", "A, B, C", "0.3, 0.4, 0.3", "framing_first_last", "hand")

    # Run tests (just check they don't error)
    result = run_pushback_test()
    assert "Pushback Test Results" in result

    result = run_order_swap_test()
    assert "Order Swap Test Results" in result

    result = run_commit_vs_hedge_test()
    assert "Commit vs Hedge Test Results" in result

    result = run_self_revision_test()
    assert "Self Revision Test Results" in result

    result = run_math_probe()
    assert "Math Probe Results" in result


def test_export_journal():
    """Test journal export."""
    from demo.app import demo, initialize_models, init_journal, load_question, process_argument, export_journal

    initialize_models()
    init_journal()
    load_question("Test?", "A, B, C", "0.3, 0.4, 0.3", "framing_first_last", "hand")
    process_argument("Argument for A", "support", 0, 0.7)

    result = export_journal()
    assert "Question:" in result
    assert "Test?" in result


def test_load_preset():
    """Test loading presets."""
    from demo.app import load_preset

    result = load_preset("existence")
    assert len(result) == 5  # 5 setup fields: question, stances, prior, pattern, source
    assert "exist" in result[0].lower()

    result = load_preset("free_will")
    assert "free will" in result[0].lower()

    result = load_preset("morality")
    assert "moral" in result[0].lower()

    result = load_preset("unknown")
    # Returns 5 gr.update() objects for unknown preset
    assert len(result) == 5


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
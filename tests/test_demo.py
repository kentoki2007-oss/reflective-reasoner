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
    assert state.collapse_threshold == 0.45  # Default conflict threshold (valid for K=3)


def test_initialize_models():
    """Test model initialization."""
    from demo.app import demo, initialize_models

    initialize_models()

    assert demo.encoder is not None
    assert demo.config is not None
    assert demo.fake_lm is not None


def test_init_journal():
    """Test journal initialization."""
    from demo.app import demo, init_journal

    init_journal()

    assert demo.journal is not None
    assert demo.journal_db_path is not None
    # Default path is now ~/.reflective_reasoner/journal.db
    assert ".reflective_reasoner" in demo.journal_db_path
    assert "journal.db" in demo.journal_db_path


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

    # Use | separator for stances (allows commas in stance text)
    result = load_question(
        "Test question?",
        "A | B | C",
        "0.3, 0.4, 0.3",
        "framing_first_last",
        "hand"
    )

    assert len(result) == 9  # Now includes checkpoint_warning and threshold_slider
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
    load_question("Test?", "A | B | C", "0.3, 0.4, 0.3", "framing_first_last", "hand")

    result = process_argument("Argument for A", "support", 0, 0.7)

    assert len(result) == 4
    assert demo.history is not None
    assert len(demo.history) == 1


def test_switch_system():
    """Test switching systems."""
    from demo.app import demo, initialize_models, init_journal, load_question, switch_system

    initialize_models()
    init_journal()
    load_question("Test?", "A | B | C", "0.3, 0.4, 0.3", "framing_first_last", "hand")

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
    from demo.app import demo, update_collapse_threshold, initialize_models, init_journal, load_question

    # Reset demo state
    demo.current_question = None
    demo.current_prior = None
    demo.system = None

    # Test without a question loaded - should not clamp
    result = update_collapse_threshold(0.9)
    assert demo.collapse_threshold == 0.9
    assert "0.90" in result

    # Now test with a question loaded - should clamp to max for K=3 (0.667)
    initialize_models()
    init_journal()
    load_question("Test?", "A | B | C", "0.3, 0.4, 0.3", "framing_first_last", "hand")

    result = update_collapse_threshold(0.9)
    assert demo.collapse_threshold == 1.0 - 1.0 / 3  # 0.666...
    assert "0.67" in result


def test_evaluation_tests():
    """Test running evaluation tests."""
    from demo.app import demo, initialize_models, init_journal, load_question
    from demo.app import (
        run_pushback_test, run_order_swap_test,
        run_commit_vs_hedge_test, run_self_revision_test, run_math_probe
    )

    initialize_models()
    init_journal()
    load_question("Test?", "A | B | C", "0.3, 0.4, 0.3", "framing_first_last", "hand")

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
    load_question("Test?", "A | B | C", "0.3, 0.4, 0.3", "framing_first_last", "hand")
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


def test_tensor_state_wrapper_collapsed():
    """Test (a): TensorStateWrapper exposes collapsed and describe_belief mentions commitment."""
    from demo.app import TensorStateWrapper
    from lm.prompt_builder import describe_belief
    import torch
    from belief.state import init_state

    stances = ["A", "B", "C"]
    rho = init_state(3, prior=[0.7, 0.2, 0.1], coherence=0.1)

    # Test wrapper exposes collapsed property
    wrapper = TensorStateWrapper(rho, history=[], collapsed=True, collapsed_index=0)
    assert wrapper.collapsed is True
    assert wrapper.collapsed_index == 0

    # Test describe_belief mentions commitment when collapsed
    desc = describe_belief(wrapper, "natural")
    assert "I've committed to this position." in desc

    # Test when not collapsed
    wrapper2 = TensorStateWrapper(rho, history=[], collapsed=False, collapsed_index=None)
    assert wrapper2.collapsed is False
    desc2 = describe_belief(wrapper2, "natural")
    assert "I've committed" not in desc2


def test_collapse_logged_once():
    """Test (b): collapse is logged to the journal exactly once."""
    from demo.app import demo, initialize_models, init_journal, load_question, process_argument
    from journal.journal import Journal
    import tempfile
    import os

    # Use temp journal path
    tmpdir = tempfile.mkdtemp()
    journal_path = Path(tmpdir) / "test_journal.db"
    os.environ["REFLECTIVE_JOURNAL_PATH"] = str(journal_path)

    try:
        # Reset demo state
        demo.journal = None
        demo.journal_db_path = None
        demo.session_id = None
        demo.question_id = None
        demo.question_qid = None
        demo.current_question = None
        demo.current_prior = None
        demo.system = None
        demo.history = []
        demo.previously_committed = False

        initialize_models(k_max=3)
        init_journal()
        load_question("Test question?", "A | B | C", "0.3, 0.4, 0.3", "framing_first_last", "hand")

        # Override the system's collapse threshold to a low value for testing
        # Also disable reopen_drop to prevent natural reopens with untrained encoder
        if demo.system_type == "BeliefWithCollapse" and demo.system:
            demo.system.collapse_rule.threshold = 0.1
            demo.system.collapse_rule.reopen_drop = 1.0  # Disable (max possible drop is 1.0)

        # Process arguments - collapse should trigger on first step due to initial high conflict
        process_argument("Neutral observation about the topic", "neutral", None, 0.1)
        process_argument("Slight evidence for A", "support", 0, 0.3)
        process_argument("Slight evidence for B", "support", 1, 0.3)

        # Close journal before checking
        if demo.journal:
            demo.journal.close()

        # Check journal events - collapse should be logged exactly once (on step 1)
        if demo.question_id:
            # Use a fresh journal instance to read
            j = Journal(journal_path)
            snapshots = j.get_snapshots(demo.question_id)
            assert len(snapshots) >= 4  # initial + 3 updates

            # Find the snapshot where collapse occurred (should be step 1)
            collapse_count = 0
            for snap in snapshots:
                events = j.get_events(snap.id)
                collapse_events = [e for e in events if e.event_type == "collapse"]
                collapse_count += len(collapse_events)

            assert collapse_count == 1, f"Expected exactly 1 collapse event total, got {collapse_count}"
            j.close()
    finally:
        # Clean up
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_reopen_logged():
    """Test (c): reopen is logged."""
    from demo.app import demo, initialize_models, init_journal, load_question, process_argument
    from journal.journal import Journal
    import tempfile
    import os
    from unittest.mock import patch

    tmpdir = tempfile.mkdtemp()
    journal_path = Path(tmpdir) / "test_journal.db"
    os.environ["REFLECTIVE_JOURNAL_PATH"] = str(journal_path)

    try:
        # Reset demo state
        demo.journal = None
        demo.journal_db_path = None
        demo.session_id = None
        demo.question_id = None
        demo.question_qid = None
        demo.current_question = None
        demo.current_prior = None
        demo.system = None
        demo.history = []
        demo.previously_committed = False

        initialize_models(k_max=3)
        init_journal()
        load_question("Test question?", "A | B | C", "0.3, 0.4, 0.3", "framing_first_last", "hand")

        # Override the system's collapse threshold to a low value for testing
        # Also disable reopen_drop to prevent natural reopens with untrained encoder
        if demo.system_type == "BeliefWithCollapse" and demo.system:
            demo.system.collapse_rule.threshold = 0.1
            demo.system.collapse_rule.reopen_drop = 1.0  # Disable (max possible drop is 1.0)

        # First, trigger collapse with weak arguments
        process_argument("Neutral observation about the topic", "neutral", None, 0.1)
        process_argument("Slight evidence for A", "support", 0, 0.3)
        process_argument("Slight evidence for B", "support", 1, 0.3)

        # Verify collapse happened
        assert demo.system.tracker.state.collapsed is True
        assert demo.system.tracker.state.collapsed_index == 1  # stance B

        # Now mock the collapse_rule.check to return a reopen event
        # This simulates what would happen if the reopen criterion was met
        reopen_event = {
            "type": "reopened",
            "index": 1,
            "stance": "B",
            "probs_before": [0.02, 0.97, 0.01],
            "entropy_before": 0.1,
            "trigger_value": 0.2,
            "step": len(demo.system.tracker.state.history),
        }

        def mock_check(*args, **kwargs):
            # Also update the state to reflect reopen
            state = args[0] if args else kwargs.get('state')
            if state is not None:
                state.collapsed = False
                state.collapsed_index = None
                state.history.append(reopen_event)
            return reopen_event

        with patch.object(demo.system.collapse_rule, 'check', side_effect=mock_check):
            # This should trigger a reopen
            process_argument("Strong counter-evidence against committed stance", "oppose", 1, 0.9)

        # Close journal before checking
        if demo.journal:
            demo.journal.close()

        # Check journal for reopen event
        if demo.question_id:
            j = Journal(journal_path)
            snapshots = j.get_snapshots(demo.question_id)
            reopen_count = 0
            for snap in snapshots:
                events = j.get_events(snap.id)
                reopen_events = [e for e in events if e.event_type == "reopen"]
                reopen_count += len(reopen_events)

            assert reopen_count >= 1, f"Expected at least 1 reopen event, got {reopen_count}"
            j.close()
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_presets_load_from_jsonl():
    """Test (d): presets load from a temp JSONL, dedupe by qid, survive stances containing commas."""
    from demo.app import _load_presets
    import tempfile
    import json
    import shutil

    tmpdir = tempfile.mkdtemp()
    jsonl_path = Path(tmpdir) / "test_presets.jsonl"

    try:
        # Write test data with duplicate qids and commas in stances
        test_data = [
            {
                "qid": "test_1",
                "question": "Question 1?",
                "stances": ["Stance A, with comma", "Stance B"],
                "prior": [0.6, 0.4],
                "pattern": "framing_first_last",
                "source": "hand"
            },
            {
                "qid": "test_1",  # Duplicate qid - should be deduplicated (last wins)
                "question": "Question 1 Duplicate?",
                "stances": ["Stance X", "Stance Y, also comma"],
                "prior": [0.5, 0.5],
                "pattern": "primacy_anchor",
                "source": "synthetic"
            },
            {
                "qid": "test_2",
                "question": "Question 2?",
                "stances": ["Stance 1", "Stance 2, comma", "Stance 3"],
                "prior": [0.3, 0.4, 0.3],
                "pattern": "commuting_opposed",
                "source": "hand"
            },
        ]

        with open(jsonl_path, "w") as f:
            for item in test_data:
                f.write(json.dumps(item) + "\n")

        presets = _load_presets(str(jsonl_path))

        # Should have 2 unique qids (deduped)
        assert len(presets) == 2
        assert "test_1" in presets
        assert "test_2" in presets

        # test_1 should have the second (last) entry's data
        q1 = presets["test_1"]
        assert q1[0] == "Question 1 Duplicate?"
        # Stances joined with " | " separator
        assert "Stance X" in q1[1]
        assert "Stance Y, also comma" in q1[1]

        # test_2 should have 3 stances with commas preserved
        q2 = presets["test_2"]
        assert "Stance 2, comma" in q2[1]
        assert q2[1].count(" | ") == 2  # 3 stances = 2 separators
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_journal_persists_across_instances():
    """Test (e): journal at default path persists across two Journal instances (env var)."""
    from journal.journal import Journal
    import tempfile
    import os
    import shutil

    tmpdir = tempfile.mkdtemp()
    journal_path = Path(tmpdir) / "persistent_journal.db"
    os.environ["REFLECTIVE_JOURNAL_PATH"] = str(journal_path)

    try:
        # First journal instance - write data
        j1 = Journal(journal_path)
        session_id = j1.start_session({"test": "persist"})
        q_id = j1.add_question(session_id, "q1", "Test?", ["A", "B"], [0.5, 0.5], "framing_first_last", "hand")
        rho = [[0.5, 0], [0, 0.5]]
        snap_id = j1.log_snapshot(q_id, 0, rho, [0.5, 0.5], 0.69, 0.69, 0.5, 0.0)
        j1.log_update(snap_id, "arg1", "Test arg", "support", 0, 0.5, [0.5, 0.5], [0.3, 0.7])
        j1.add_conclusion(q_id, 1, [0.3, 0.7], "B won")
        j1.end_session(session_id)
        j1.close()

        # Second journal instance - read data
        j2 = Journal(journal_path)
        sessions = j2.list_sessions()
        assert len(sessions) == 1
        assert sessions[0].id == session_id

        question = j2.get_question_by_qid(session_id, "q1")
        assert question is not None
        assert question.question_text == "Test?"

        snapshots = j2.get_snapshots(q_id)
        assert len(snapshots) == 1

        events = j2.get_events(snap_id)
        assert len(events) == 1

        conclusion = j2.get_conclusion(q_id)
        assert conclusion is not None
        assert conclusion.final_stance == 1

        j2.close()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_load_context_reaches_system_prompt():
    """Test (f): load_context output reaches the system prompt."""
    from demo.app import demo, initialize_models, init_journal, load_question, process_argument, _load_journal_context
    from lm.prompt_builder import build_system_prompt, describe_belief
    from belief.state import BeliefState, init_state
    from journal.journal import Journal
    import tempfile
    import os

    tmpdir = tempfile.mkdtemp()
    journal_path = Path(tmpdir) / "test_journal.db"
    os.environ["REFLECTIVE_JOURNAL_PATH"] = str(journal_path)

    try:
        # Reset demo state
        demo.journal = None
        demo.journal_db_path = None
        demo.session_id = None
        demo.question_id = None
        demo.question_qid = None
        demo.current_question = None
        demo.current_prior = None
        demo.system = None
        demo.history = []
        demo.previously_committed = False

        initialize_models(k_max=3)
        init_journal()
        load_question("Test question?", "A | B | C", "0.3, 0.4, 0.3", "framing_first_last", "hand")

        # Add some history to journal
        process_argument("Argument for A", "support", 0, 0.7)
        process_argument("Argument for B", "support", 1, 0.6)

        # End session to persist
        demo.journal.end_session(demo.session_id)

        # Now simulate a NEW session loading context for the same qid
        # We need to create a new journal instance with the same qid
        demo2_journal = Journal(journal_path)
        session_id2 = demo2_journal.start_session({"demo": True})
        demo2_journal.add_question(
            session_id2, demo.question_qid, "Test question?",
            ["A", "B", "C"], [0.3, 0.4, 0.3], "framing_first_last", "hand"
        )
        demo2_journal.end_session(session_id2)
        demo2_journal.close()

        # Now load context using the demo's journal (which should find the previous session)
        # First reset and reload
        demo.journal = None
        demo.journal_db_path = None
        demo.session_id = None
        demo.question_id = None
        demo.question_qid = None
        demo.current_question = None
        demo.current_prior = None
        demo.system = None
        demo.history = []

        init_journal()
        load_question("Test question?", "A | B | C", "0.3, 0.4, 0.3", "framing_first_last", "hand")

        # Check that journal context is loaded
        journal_ctx = _load_journal_context()
        assert journal_ctx is not None
        assert "Previous sessions on this question" in journal_ctx
        assert "Test question?" in journal_ctx

        # Build system prompt with journal context
        state = demo.system.tracker.state
        prompt = build_system_prompt(state, journal_ctx=journal_ctx)

        assert "Journal context:" in prompt
        assert "Previous sessions on this question" in prompt
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
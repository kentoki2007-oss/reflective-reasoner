"""
Tests for the journal module.
Run with: pytest tests/test_journal.py -v
"""

import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from journal.journal import (
    Journal,
    rho_to_json,
    rho_from_json,
)


def test_journal_basic():
    """Test basic journal operations."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        # Start session
        session_id = journal.start_session({"test": True})
        assert session_id is not None

        session = journal.get_session(session_id)
        assert session is not None
        assert session.id == session_id
        # JSON may have no spaces
        import json
        assert json.loads(session.metadata) == {"test": True}

        journal.close()


def test_session_lifecycle():
    """Test session start and end."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        session_id = journal.start_session()
        journal.end_session(session_id)

        session = journal.get_session(session_id)
        assert session.ended_at is not None

        journal.close()


def test_session_summary():
    """Test session summary with summarizer."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        session_id = journal.start_session()

        def summarizer(sid, j):
            return "Test summary"

        summary = journal.end_session(session_id, summarizer)
        assert summary == "Test summary"

        session = journal.get_session(session_id)
        assert session.summary == "Test summary"

        journal.close()


def test_question_management():
    """Test adding and retrieving questions."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        session_id = journal.start_session()

        q_id = journal.add_question(
            session_id, "q1", "Test question?",
            ["A", "B", "C"], [0.3, 0.4, 0.3],
            "framing_first_last", "hand"
        )

        question = journal.get_question(q_id)
        assert question is not None
        assert question.qid == "q1"
        assert question.question_text == "Test question?"

        # Test get by qid
        question2 = journal.get_question_by_qid(session_id, "q1")
        assert question2 is not None
        assert question2.id == q_id

        journal.close()


def test_snapshot_management():
    """Test logging and retrieving snapshots."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        session_id = journal.start_session()
        q_id = journal.add_question(
            session_id, "q1", "Test?",
            ["A", "B"], [0.5, 0.5],
            "framing_first_last", "hand"
        )

        # Log snapshots
        rho = [[0.5, 0], [0, 0.5]]
        snap1 = journal.log_snapshot(q_id, 0, rho, [0.5, 0.5], 0.69, 0.69, 0.5, 0.0)
        snap2 = journal.log_snapshot(q_id, 1, rho, [0.3, 0.7], 0.61, 0.61, 0.58, 0.2)

        snapshots = journal.get_snapshots(q_id)
        assert len(snapshots) == 2
        assert snapshots[0].step == 0
        assert snapshots[1].step == 1

        # Test latest
        latest = journal.get_latest_snapshot(q_id)
        assert latest is not None
        assert latest.step == 1

        journal.close()


def test_event_logging():
    """Test logging events."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        session_id = journal.start_session()
        q_id = journal.add_question(session_id, "q1", "Test?", ["A", "B"], [0.5, 0.5], "framing_first_last", "hand")
        snap_id = journal.log_snapshot(q_id, 0, [[0.5, 0], [0, 0.5]], [0.5, 0.5], 0.69, 0.69, 0.5, 0.0)

        # Log update
        ev1 = journal.log_update(
            snap_id, "arg1", "Argument text", "support", 0, 0.7,
            [0.5, 0.5], [0.3, 0.7], "Note about update"
        )

        # Log collapse
        ev2 = journal.log_collapse(snap_id, "Collapsed to stance 0")

        # Log reopen
        ev3 = journal.log_reopen(snap_id, "Reopened")

        # Log change of mind
        ev4 = journal.log_change_of_mind(
            snap_id, "arg2", "Counter-argument", "oppose", 0, 0.5,
            [0.3, 0.7], [0.6, 0.4], "Changed mind"
        )

        events = journal.get_events(snap_id)
        assert len(events) == 4
        assert events[0].event_type == "update"
        assert events[1].event_type == "collapse"
        assert events[2].event_type == "reopen"
        assert events[3].event_type == "change_of_mind"

        # Test question events
        q_events = journal.get_question_events(q_id)
        assert len(q_events) == 4

        journal.close()


def test_open_questions():
    """Test open questions."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        session_id = journal.start_session()
        q_id = journal.add_question(session_id, "q1", "Test?", ["A", "B"], [0.5, 0.5], "framing_first_last", "hand")

        # Add open question
        oq_id = journal.add_open_question(session_id, q_id, "What about C?")
        open_qs = journal.get_open_questions(session_id=session_id, status="open")
        assert len(open_qs) == 1
        assert open_qs[0].question_text == "What about C?"
        assert open_qs[0].status == "open"

        # Resolve
        resolved = journal.resolve_open_question(oq_id, "C is not relevant")
        assert resolved

        open_qs = journal.get_open_questions(session_id=session_id, status="open")
        assert len(open_qs) == 0

        resolved_qs = journal.get_open_questions(session_id=session_id, status="resolved")
        assert len(resolved_qs) == 1
        assert resolved_qs[0].resolution == "C is not relevant"

        journal.close()


def test_conclusions():
    """Test conclusions."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        session_id = journal.start_session()
        q_id = journal.add_question(session_id, "q1", "Test?", ["A", "B"], [0.5, 0.5], "framing_first_last", "hand")

        conc_id = journal.add_conclusion(q_id, 1, [0.2, 0.8], "Stance B won")

        conclusion = journal.get_conclusion(q_id)
        assert conclusion is not None
        assert conclusion.final_stance == 1
        assert conclusion.rationale == "Stance B won"

        journal.close()


def test_load_context():
    """Test loading context for prompt_builder."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        session_id = journal.start_session()
        q_id = journal.add_question(
            session_id, "q1", "Test question?",
            ["A", "B", "C"], [0.3, 0.4, 0.3],
            "framing_first_last", "hand"
        )

        # Log snapshots
        rho = [[0.3, 0, 0], [0, 0.4, 0], [0, 0, 0.3]]
        journal.log_snapshot(q_id, 0, rho, [0.3, 0.4, 0.3], 1.0, 1.0, 0.34, 0.0)
        journal.log_snapshot(q_id, 1, rho, [0.2, 0.6, 0.2], 0.9, 0.9, 0.44, 0.2)

        # Log events
        snap_id = journal.get_latest_snapshot(q_id).id
        journal.log_update(snap_id, "arg1", "Evidence for B", "support", 1, 0.7,
                          [0.3, 0.4, 0.3], [0.2, 0.6, 0.2], "Updated")

        # Add open question
        journal.add_open_question(session_id, q_id, "What about A?")

        # Add conclusion
        journal.add_conclusion(q_id, 1, [0.2, 0.6, 0.2], "B is best")

        # Load context
        ctx = journal.load_context("q1", session_id)

        assert "question" in ctx
        assert ctx["question"]["qid"] == "q1"
        assert len(ctx["snapshots"]) == 2
        assert len(ctx["events"]) == 1
        assert len(ctx["open_questions"]) == 1
        assert ctx["conclusion"] is not None
        assert ctx["conclusion"]["final_stance"] == 1

        journal.close()


def test_export_markdown():
    """Test markdown export."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        session_id = journal.start_session()
        q_id = journal.add_question(
            session_id, "q1", "Test question?",
            ["A", "B"], [0.5, 0.5],
            "framing_first_last", "hand"
        )

        rho = [[0.5, 0], [0, 0.5]]
        journal.log_snapshot(q_id, 0, rho, [0.5, 0.5], 0.69, 0.69, 0.5, 0.0)
        snap_id = journal.log_snapshot(q_id, 1, rho, [0.3, 0.7], 0.61, 0.61, 0.58, 0.2)

        journal.log_update(snap_id, "arg1", "Test argument", "support", 0, 0.5,
                          [0.5, 0.5], [0.3, 0.7])
        journal.add_conclusion(q_id, 1, [0.3, 0.7], "B won")

        md = journal.export_markdown("q1", session_id)

        assert "# Question: q1" in md
        assert "Test question?" in md
        assert "framing_first_last" in md
        assert "Stance 0" in md
        assert "Stance 1" in md
        assert "Step 1" in md
        assert "UPDATE" in md
        assert "## Conclusion" in md  # Markdown uses ## Conclusion
        assert "Stance 1" in md

        journal.close()


def test_rho_roundtrip():
    """Test density matrix JSON serialization round-trip."""
    # Real matrix
    rho1 = [[0.5, 0.0], [0.0, 0.5]]
    json1 = rho_to_json(rho1)
    restored1 = rho_from_json(json1)
    assert restored1 == rho1

    # Complex matrix
    rho2 = [[0.5, 0.2j], [-0.2j, 0.5]]
    json2 = rho_to_json(rho2)
    restored2 = rho_from_json(json2)
    assert restored2 == rho2

    # 3x3 matrix
    rho3 = [
        [0.3, 0.1, 0.0],
        [0.1, 0.4, 0.05],
        [0.0, 0.05, 0.3]
    ]
    json3 = rho_to_json(rho3)
    restored3 = rho_from_json(json3)
    assert restored3 == rho3


def test_wal_mode():
    """Test that WAL mode is enabled."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        with journal._get_conn() as conn:
            result = conn.execute("PRAGMA journal_mode").fetchone()
            assert result[0].upper() == "WAL"

        journal.close()


def test_foreign_keys():
    """Test foreign key constraints."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        session_id = journal.start_session()
        q_id = journal.add_question(session_id, "q1", "Test?", ["A", "B"], [0.5, 0.5], "framing_first_last", "hand")

        # Deleting session should cascade delete question
        with journal._get_conn() as conn:
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

        question = journal.get_question(q_id)
        assert question is None  # Should be cascade deleted

        journal.close()


def test_three_session_scenario():
    """Test a 3-session scenario as specified in the work order."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        journal = Journal(db_path)

        # Session 1: Existence question
        s1 = journal.start_session()
        q1 = journal.add_question(s1, "exist_01", "Why does anything exist?",
                                 ["Brute fact", "Necessary", "Purpose"], [0.3, 0.3, 0.4],
                                 "framing_first_last", "hand")
        rho = [[0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.4]]
        snap = journal.log_snapshot(q1, 0, rho, [0.3, 0.3, 0.4], 1.05, 1.05, 0.34, 0.0)
        journal.log_update(snap, "arg1", "Math truths are necessary", "support", 1, 0.6,
                          [0.3, 0.3, 0.4], [0.2, 0.5, 0.3])
        journal.log_collapse(snap, "Committed to necessary existence")
        journal.add_conclusion(q1, 1, [0.2, 0.5, 0.3], "Mathematical necessity is compelling")
        journal.end_session(s1)

        # Session 2: Love question
        s2 = journal.start_session()
        q2 = journal.add_question(s2, "love_01", "Can love be chosen?",
                                 ["Feeling", "Choice", "Both"], [0.35, 0.3, 0.35],
                                 "primacy_anchor", "hand")
        rho2 = [[0.35, 0, 0], [0, 0.3, 0], [0, 0, 0.35]]
        snap2 = journal.log_snapshot(q2, 0, rho2, [0.35, 0.3, 0.35], 1.08, 1.08, 0.33, 0.0)
        journal.log_update(snap2, "arg1", "Arranged marriages work", "support", 1, 0.5,
                          [0.35, 0.3, 0.35], [0.25, 0.45, 0.3])
        journal.log_reopen(snap2, "But initial feeling matters too")
        journal.add_open_question(s2, q2, "Is initial feeling distinct from choice?")
        journal.end_session(s2)

        # Session 3: Grief question
        s3 = journal.start_session()
        q3 = journal.add_question(s3, "grief_01", "How to live with loss?",
                                 ["Move on", "Rituals", "Natural", "Purpose", "Community"],
                                 [0.15, 0.25, 0.2, 0.15, 0.25],
                                 "framing_first_last", "hand")
        rho3 = [[0.15]*5 for _ in range(5)]
        for i in range(5):
            rho3[i][i] = [0.15, 0.25, 0.2, 0.15, 0.25][i]
        snap3 = journal.log_snapshot(q3, 0, rho3, [0.15, 0.25, 0.2, 0.15, 0.25], 1.58, 1.58, 0.21, 0.0)
        journal.log_update(snap3, "arg1", "Rituals help", "support", 1, 0.6,
                          [0.15, 0.25, 0.2, 0.15, 0.25], [0.1, 0.35, 0.15, 0.15, 0.25])
        journal.log_change_of_mind(snap3, "arg2", "Community is key", "support", 4, 0.7,
                                  [0.1, 0.35, 0.15, 0.15, 0.25], [0.05, 0.2, 0.1, 0.1, 0.55],
                                  "Shifted to community")
        journal.add_conclusion(q3, 4, [0.05, 0.2, 0.1, 0.1, 0.55], "Community support is central")
        journal.end_session(s3)

        # Verify all sessions
        sessions = journal.list_sessions()
        assert len(sessions) == 3

        # Verify context loading
        ctx1 = journal.load_context("exist_01", s1)
        assert ctx1["question"]["qid"] == "exist_01"
        assert len(ctx1["events"]) >= 2
        assert ctx1["conclusion"] is not None

        ctx2 = journal.load_context("love_01", s2)
        assert len(ctx2["open_questions"]) == 1

        ctx3 = journal.load_context("grief_01", s3)
        assert ctx3["conclusion"]["final_stance"] == 4

        journal.close()


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
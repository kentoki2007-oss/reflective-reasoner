#!/usr/bin/env python3
"""
Journal module for Reflective Reasoner.

SQLite3-based journal with WAL mode for tracking reasoning sessions.
Tables: sessions, questions, snapshots, events, open_questions, conclusions.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


# -----------------------------------------------------------------------------
# Data Classes
# -----------------------------------------------------------------------------

@dataclass
class Session:
    """A reasoning session."""
    id: str
    started_at: str  # ISO format UTC
    ended_at: Optional[str] = None
    summary: Optional[str] = None
    metadata: Optional[str] = None  # JSON string


@dataclass
class Question:
    """A question within a session."""
    id: str
    session_id: str
    qid: str  # External question ID from dataset
    question_text: str
    stances: str  # JSON list
    prior: str  # JSON list
    pattern: str
    source: str
    created_at: str


@dataclass
class Snapshot:
    """A belief state snapshot."""
    id: str
    question_id: str
    step: int
    rho: str  # JSON serialized density matrix
    stance_probs: str  # JSON list
    vn_entropy: float
    shannon_entropy: float
    purity: float
    coherence_l1: float
    created_at: str


@dataclass
class Event:
    """An event in the reasoning process."""
    id: str
    snapshot_id: str
    event_type: str  # "update", "collapse", "reopen", "change_of_mind"
    created_at: str
    argument_id: Optional[str] = None
    argument_text: Optional[str] = None
    argument_kind: Optional[str] = None  # "support", "oppose", "neutral"
    target_stance: Optional[int] = None
    strength: Optional[float] = None
    prior_probs: Optional[str] = None  # JSON list
    posterior_probs: Optional[str] = None  # JSON list
    note: Optional[str] = None


@dataclass
class OpenQuestion:
    """An open question flagged during reasoning."""
    id: str
    session_id: str
    question_id: str
    question_text: str
    status: str  # "open", "resolved"
    created_at: str
    resolved_at: Optional[str] = None
    resolution: Optional[str] = None


@dataclass
class Conclusion:
    """A conclusion reached at the end of a question."""
    id: str
    question_id: str
    final_stance: int
    final_probs: str  # JSON list
    rationale: str
    created_at: str


# -----------------------------------------------------------------------------
# Database Setup
# -----------------------------------------------------------------------------

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    summary TEXT,
    metadata TEXT
);

CREATE TABLE IF NOT EXISTS questions (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    qid TEXT NOT NULL,
    question_text TEXT NOT NULL,
    stances TEXT NOT NULL,
    prior TEXT NOT NULL,
    pattern TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_questions_session ON questions(session_id);
CREATE INDEX IF NOT EXISTS idx_questions_qid ON questions(qid);

CREATE TABLE IF NOT EXISTS snapshots (
    id TEXT PRIMARY KEY,
    question_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    rho TEXT NOT NULL,
    stance_probs TEXT NOT NULL,
    vn_entropy REAL NOT NULL,
    shannon_entropy REAL NOT NULL,
    purity REAL NOT NULL,
    coherence_l1 REAL NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (question_id) REFERENCES questions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_snapshots_question ON snapshots(question_id);

CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    snapshot_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    argument_id TEXT,
    argument_text TEXT,
    argument_kind TEXT,
    target_stance INTEGER,
    strength REAL,
    prior_probs TEXT,
    posterior_probs TEXT,
    note TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (snapshot_id) REFERENCES snapshots(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_events_snapshot ON events(snapshot_id);

CREATE TABLE IF NOT EXISTS open_questions (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    question_id TEXT NOT NULL,
    question_text TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    resolution TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
    FOREIGN KEY (question_id) REFERENCES questions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_open_questions_session ON open_questions(session_id);
CREATE INDEX IF NOT EXISTS idx_open_questions_status ON open_questions(status);

CREATE TABLE IF NOT EXISTS conclusions (
    id TEXT PRIMARY KEY,
    question_id TEXT NOT NULL,
    final_stance INTEGER NOT NULL,
    final_probs TEXT NOT NULL,
    rationale TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (question_id) REFERENCES questions(id) ON DELETE CASCADE
);
"""


def _utc_now() -> str:
    """Get current UTC time in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(obj: Any) -> str:
    """JSON dump with consistent formatting."""
    return json.dumps(obj, separators=(",", ":"))


def _json_loads(s: str) -> Any:
    """JSON load."""
    return json.loads(s)


# -----------------------------------------------------------------------------
# Journal Class
# -----------------------------------------------------------------------------

class Journal:
    """SQLite3 journal for tracking reasoning sessions."""

    def __init__(self, db_path: str | Path):
        """
        Initialize journal.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _init_db(self):
        """Initialize database schema."""
        with self._get_conn() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _get_conn(self):
        """Get database connection with proper configuration."""
        if self._conn is None:
            self._conn = sqlite3.connect(
                self.db_path,
                detect_types=sqlite3.PARSE_DECLTYPES,
                isolation_level=None,  # Autocommit mode
            )
            self._conn.row_factory = sqlite3.Row
        try:
            yield self._conn
        except Exception:
            self._conn.rollback()
            raise

    def close(self):
        """Close database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # -------------------------------------------------------------------------
    # Session Management
    # -------------------------------------------------------------------------

    def start_session(self, metadata: dict | None = None) -> str:
        """
        Start a new reasoning session.

        Args:
            metadata: Optional metadata dict (will be JSON serialized)

        Returns:
            Session ID
        """
        session_id = str(uuid.uuid4())
        now = _utc_now()
        meta_json = _json_dumps(metadata) if metadata else None

        with self._get_conn() as conn:
            conn.execute(
                "INSERT INTO sessions (id, started_at, metadata) VALUES (?, ?, ?)",
                (session_id, now, meta_json)
            )

        return session_id

    def end_session(self, session_id: str, summarizer: callable = None) -> str | None:
        """
        End a session and optionally generate a summary.

        Args:
            session_id: Session ID
            summarizer: Optional callable(session_id, journal) -> summary string

        Returns:
            Summary string if summarizer provided, else None
        """
        now = _utc_now()
        summary = None

        if summarizer:
            summary = summarizer(session_id, self)

        with self._get_conn() as conn:
            conn.execute(
                "UPDATE sessions SET ended_at = ?, summary = ? WHERE id = ?",
                (now, summary, session_id)
            )

        return summary

    def get_session(self, session_id: str) -> Optional[Session]:
        """Get session by ID."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()

        if row:
            return Session(
                id=row["id"],
                started_at=row["started_at"],
                ended_at=row["ended_at"],
                summary=row["summary"],
                metadata=row["metadata"],
            )
        return None

    def list_sessions(self) -> list[Session]:
        """List all sessions."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY started_at DESC"
            ).fetchall()

        return [
            Session(
                id=row["id"],
                started_at=row["started_at"],
                ended_at=row["ended_at"],
                summary=row["summary"],
                metadata=row["metadata"],
            )
            for row in rows
        ]

    # -------------------------------------------------------------------------
    # Question Management
    # -------------------------------------------------------------------------

    def add_question(
        self,
        session_id: str,
        qid: str,
        question_text: str,
        stances: list[str],
        prior: list[float],
        pattern: str,
        source: str,
    ) -> str:
        """
        Add a question to a session.

        Args:
            session_id: Session ID
            qid: External question ID from dataset
            question_text: The question text
            stances: List of stance descriptions
            prior: Prior probability distribution
            pattern: Order-effect pattern
            source: "hand" or "llm"

        Returns:
            Question ID
        """
        question_id = str(uuid.uuid4())
        now = _utc_now()

        with self._get_conn() as conn:
            conn.execute(
                """INSERT INTO questions
                   (id, session_id, qid, question_text, stances, prior, pattern, source, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (question_id, session_id, qid, question_text,
                 _json_dumps(stances), _json_dumps(prior), pattern, source, now)
            )

        return question_id

    def get_question(self, question_id: str) -> Optional[Question]:
        """Get question by ID."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM questions WHERE id = ?", (question_id,)
            ).fetchone()

        if row:
            return Question(
                id=row["id"],
                session_id=row["session_id"],
                qid=row["qid"],
                question_text=row["question_text"],
                stances=row["stances"],
                prior=row["prior"],
                pattern=row["pattern"],
                source=row["source"],
                created_at=row["created_at"],
            )
        return None

    def get_question_by_qid(self, session_id: str, qid: str) -> Optional[Question]:
        """Get question by session and external qid."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM questions WHERE session_id = ? AND qid = ?",
                (session_id, qid)
            ).fetchone()

        if row:
            return Question(
                id=row["id"],
                session_id=row["session_id"],
                qid=row["qid"],
                question_text=row["question_text"],
                stances=row["stances"],
                prior=row["prior"],
                pattern=row["pattern"],
                source=row["source"],
                created_at=row["created_at"],
            )
        return None

    # -------------------------------------------------------------------------
    # Snapshot Management
    # -------------------------------------------------------------------------

    def log_snapshot(
        self,
        question_id: str,
        step: int,
        rho: list[list[complex]],  # Density matrix
        stance_probs: list[float],
        vn_entropy: float,
        shannon_entropy: float,
        purity: float,
        coherence_l1: float,
    ) -> str:
        """
        Log a belief state snapshot.

        Args:
            question_id: Question ID
            step: Step number (0 = initial)
            rho: Density matrix as list of lists of complex numbers
            stance_probs: Stance probabilities
            vn_entropy: Von Neumann entropy
            shannon_entropy: Shannon entropy
            purity: Purity (tr(rho^2))
            coherence_l1: L1 coherence

        Returns:
            Snapshot ID
        """
        snapshot_id = str(uuid.uuid4())
        now = _utc_now()

        # Serialize complex matrix
        rho_serializable = [
            [{"re": c.real, "im": c.imag} for c in row]
            for row in rho
        ]

        with self._get_conn() as conn:
            conn.execute(
                """INSERT INTO snapshots
                   (id, question_id, step, rho, stance_probs, vn_entropy,
                    shannon_entropy, purity, coherence_l1, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (snapshot_id, question_id, step,
                 _json_dumps(rho_serializable), _json_dumps(stance_probs),
                 vn_entropy, shannon_entropy, purity, coherence_l1, now)
            )

        return snapshot_id

    def get_snapshots(self, question_id: str) -> list[Snapshot]:
        """Get all snapshots for a question."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM snapshots WHERE question_id = ? ORDER BY step",
                (question_id,)
            ).fetchall()

        return [
            Snapshot(
                id=row["id"],
                question_id=row["question_id"],
                step=row["step"],
                rho=row["rho"],
                stance_probs=row["stance_probs"],
                vn_entropy=row["vn_entropy"],
                shannon_entropy=row["shannon_entropy"],
                purity=row["purity"],
                coherence_l1=row["coherence_l1"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def get_latest_snapshot(self, question_id: str) -> Optional[Snapshot]:
        """Get the latest snapshot for a question."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM snapshots WHERE question_id = ? ORDER BY step DESC LIMIT 1",
                (question_id,)
            ).fetchone()

        if row:
            return Snapshot(
                id=row["id"],
                question_id=row["question_id"],
                step=row["step"],
                rho=row["rho"],
                stance_probs=row["stance_probs"],
                vn_entropy=row["vn_entropy"],
                shannon_entropy=row["shannon_entropy"],
                purity=row["purity"],
                coherence_l1=row["coherence_l1"],
                created_at=row["created_at"],
            )
        return None

    # -------------------------------------------------------------------------
    # Event Management
    # -------------------------------------------------------------------------

    def log_event(
        self,
        snapshot_id: str,
        event_type: str,
        argument_id: str = None,
        argument_text: str = None,
        argument_kind: str = None,
        target_stance: int = None,
        strength: float = None,
        prior_probs: list[float] = None,
        posterior_probs: list[float] = None,
        note: str = None,
    ) -> str:
        """
        Log an event.

        Args:
            snapshot_id: Snapshot ID this event is associated with
            event_type: "update", "collapse", "reopen", "change_of_mind"
            argument_id: Optional argument ID
            argument_text: Optional argument text
            argument_kind: Optional "support", "oppose", "neutral"
            target_stance: Optional target stance index
            strength: Optional argument strength
            prior_probs: Optional prior probabilities
            posterior_probs: Optional posterior probabilities
            note: Optional descriptive note

        Returns:
            Event ID
        """
        event_id = str(uuid.uuid4())
        now = _utc_now()

        with self._get_conn() as conn:
            conn.execute(
                """INSERT INTO events
                   (id, snapshot_id, event_type, argument_id, argument_text,
                    argument_kind, target_stance, strength, prior_probs,
                    posterior_probs, note, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (event_id, snapshot_id, event_type, argument_id, argument_text,
                 argument_kind, target_stance, strength,
                 _json_dumps(prior_probs) if prior_probs else None,
                 _json_dumps(posterior_probs) if posterior_probs else None,
                 note, now)
            )

        return event_id

    def log_update(
        self,
        snapshot_id: str,
        argument_id: str,
        argument_text: str,
        argument_kind: str,
        target_stance: int,
        strength: float,
        prior_probs: list[float],
        posterior_probs: list[float],
        note: str = None,
    ) -> str:
        """Log an update event."""
        return self.log_event(
            snapshot_id, "update",
            argument_id=argument_id,
            argument_text=argument_text,
            argument_kind=argument_kind,
            target_stance=target_stance,
            strength=strength,
            prior_probs=prior_probs,
            posterior_probs=posterior_probs,
            note=note,
        )

    def log_collapse(self, snapshot_id: str, note: str = None) -> str:
        """Log a collapse event."""
        return self.log_event(snapshot_id, "collapse", note=note)

    def log_reopen(self, snapshot_id: str, note: str = None) -> str:
        """Log a reopen event."""
        return self.log_event(snapshot_id, "reopen", note=note)

    def log_change_of_mind(
        self,
        snapshot_id: str,
        argument_id: str,
        argument_text: str,
        argument_kind: str,
        target_stance: int,
        strength: float,
        prior_probs: list[float],
        posterior_probs: list[float],
        note: str = None,
    ) -> str:
        """Log a change_of_mind event."""
        return self.log_event(
            snapshot_id, "change_of_mind",
            argument_id=argument_id,
            argument_text=argument_text,
            argument_kind=argument_kind,
            target_stance=target_stance,
            strength=strength,
            prior_probs=prior_probs,
            posterior_probs=posterior_probs,
            note=note,
        )

    def get_events(self, snapshot_id: str) -> list[Event]:
        """Get all events for a snapshot."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE snapshot_id = ? ORDER BY created_at",
                (snapshot_id,)
            ).fetchall()

        return [
            Event(
                id=row["id"],
                snapshot_id=row["snapshot_id"],
                event_type=row["event_type"],
                created_at=row["created_at"],
                argument_id=row["argument_id"],
                argument_text=row["argument_text"],
                argument_kind=row["argument_kind"],
                target_stance=row["target_stance"],
                strength=row["strength"],
                prior_probs=row["prior_probs"],
                posterior_probs=row["posterior_probs"],
                note=row["note"],
            )
            for row in rows
        ]

    def get_question_events(self, question_id: str) -> list[Event]:
        """Get all events for a question (via snapshots)."""
        with self._get_conn() as conn:
            rows = conn.execute(
                """SELECT e.* FROM events e
                   JOIN snapshots s ON e.snapshot_id = s.id
                   WHERE s.question_id = ?
                   ORDER BY e.created_at""",
                (question_id,)
            ).fetchall()

        return [
            Event(
                id=row["id"],
                snapshot_id=row["snapshot_id"],
                event_type=row["event_type"],
                created_at=row["created_at"],
                argument_id=row["argument_id"],
                argument_text=row["argument_text"],
                argument_kind=row["argument_kind"],
                target_stance=row["target_stance"],
                strength=row["strength"],
                prior_probs=row["prior_probs"],
                posterior_probs=row["posterior_probs"],
                note=row["note"],
            )
            for row in rows
        ]

    # -------------------------------------------------------------------------
    # Open Questions
    # -------------------------------------------------------------------------

    def add_open_question(
        self,
        session_id: str,
        question_id: str,
        question_text: str,
    ) -> str:
        """
        Add an open question.

        Args:
            session_id: Session ID
            question_id: Question ID
            question_text: The open question text

        Returns:
            Open question ID
        """
        oq_id = str(uuid.uuid4())
        now = _utc_now()

        with self._get_conn() as conn:
            conn.execute(
                """INSERT INTO open_questions
                   (id, session_id, question_id, question_text, status, created_at)
                   VALUES (?, ?, ?, ?, 'open', ?)""",
                (oq_id, session_id, question_id, question_text, now)
            )

        return oq_id

    def resolve_open_question(
        self,
        open_question_id: str,
        resolution: str,
    ) -> bool:
        """
        Resolve an open question.

        Args:
            open_question_id: Open question ID
            resolution: Resolution text

        Returns:
            True if resolved, False if not found
        """
        now = _utc_now()

        with self._get_conn() as conn:
            cursor = conn.execute(
                """UPDATE open_questions
                   SET status = 'resolved', resolved_at = ?, resolution = ?
                   WHERE id = ? AND status = 'open'""",
                (now, resolution, open_question_id)
            )
            return cursor.rowcount > 0

    def get_open_questions(
        self,
        session_id: str = None,
        question_id: str = None,
        status: str = None,
    ) -> list[OpenQuestion]:
        """Get open questions with optional filters."""
        query = "SELECT * FROM open_questions WHERE 1=1"
        params = []

        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)
        if question_id:
            query += " AND question_id = ?"
            params.append(question_id)
        if status:
            query += " AND status = ?"
            params.append(status)

        query += " ORDER BY created_at"

        with self._get_conn() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            OpenQuestion(
                id=row["id"],
                session_id=row["session_id"],
                question_id=row["question_id"],
                question_text=row["question_text"],
                status=row["status"],
                created_at=row["created_at"],
                resolved_at=row["resolved_at"],
                resolution=row["resolution"],
            )
            for row in rows
        ]

    # -------------------------------------------------------------------------
    # Conclusions
    # -------------------------------------------------------------------------

    def add_conclusion(
        self,
        question_id: str,
        final_stance: int,
        final_probs: list[float],
        rationale: str,
    ) -> str:
        """
        Add a conclusion for a question.

        Args:
            question_id: Question ID
            final_stance: Final stance index
            final_probs: Final probability distribution
            rationale: Explanation for the conclusion

        Returns:
            Conclusion ID
        """
        conclusion_id = str(uuid.uuid4())
        now = _utc_now()

        with self._get_conn() as conn:
            conn.execute(
                """INSERT INTO conclusions
                   (id, question_id, final_stance, final_probs, rationale, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (conclusion_id, question_id, final_stance,
                 _json_dumps(final_probs), rationale, now)
            )

        return conclusion_id

    def get_conclusion(self, question_id: str) -> Optional[Conclusion]:
        """Get conclusion for a question."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM conclusions WHERE question_id = ?",
                (question_id,)
            ).fetchone()

        if row:
            return Conclusion(
                id=row["id"],
                question_id=row["question_id"],
                final_stance=row["final_stance"],
                final_probs=row["final_probs"],
                rationale=row["rationale"],
                created_at=row["created_at"],
            )
        return None

    # -------------------------------------------------------------------------
    # Context Loading
    # -------------------------------------------------------------------------

    def load_context(self, qid: str, session_id: str = None) -> dict[str, Any]:
        """
        Load journal context for a question (for prompt_builder).

        Args:
            qid: External question ID
            session_id: Optional session ID (uses latest if not provided)

        Returns:
            Context dictionary with question, snapshots, events, open questions
        """
        if session_id is None:
            # Get latest session with this qid
            with self._get_conn() as conn:
                row = conn.execute(
                    """SELECT session_id FROM questions
                       WHERE qid = ? ORDER BY created_at DESC LIMIT 1""",
                    (qid,)
                ).fetchone()
            if not row:
                return {}
            session_id = row["session_id"]

        question = self.get_question_by_qid(session_id, qid)
        if not question:
            return {}

        snapshots = self.get_snapshots(question.id)
        events = self.get_question_events(question.id)
        open_qs = self.get_open_questions(question_id=question.id, status="open")
        conclusion = self.get_conclusion(question.id)

        return {
            "question": {
                "id": question.id,
                "qid": question.qid,
                "text": question.question_text,
                "stances": _json_loads(question.stances),
                "prior": _json_loads(question.prior),
                "pattern": question.pattern,
                "source": question.source,
            },
            "snapshots": [
                {
                    "id": s.id,
                    "step": s.step,
                    "rho": _json_loads(s.rho),
                    "stance_probs": _json_loads(s.stance_probs),
                    "vn_entropy": s.vn_entropy,
                    "shannon_entropy": s.shannon_entropy,
                    "purity": s.purity,
                    "coherence_l1": s.coherence_l1,
                }
                for s in snapshots
            ],
            "events": [
                {
                    "id": e.id,
                    "type": e.event_type,
                    "argument_id": e.argument_id,
                    "argument_text": e.argument_text,
                    "argument_kind": e.argument_kind,
                    "target_stance": e.target_stance,
                    "strength": e.strength,
                    "prior_probs": _json_loads(e.prior_probs) if e.prior_probs else None,
                    "posterior_probs": _json_loads(e.posterior_probs) if e.posterior_probs else None,
                    "note": e.note,
                    "created_at": e.created_at,
                }
                for e in events
            ],
            "open_questions": [
                {
                    "id": oq.id,
                    "text": oq.question_text,
                    "created_at": oq.created_at,
                }
                for oq in open_qs
            ],
            "conclusion": {
                "final_stance": conclusion.final_stance,
                "final_probs": _json_loads(conclusion.final_probs),
                "rationale": conclusion.rationale,
            } if conclusion else None,
        }

    # -------------------------------------------------------------------------
    # Export
    # -------------------------------------------------------------------------

    def export_markdown(self, qid: str, session_id: str = None) -> str:
        """
        Export question history as Markdown.

        Args:
            qid: External question ID
            session_id: Optional session ID

        Returns:
            Markdown string
        """
        ctx = self.load_context(qid, session_id)
        if not ctx:
            return f"# No data found for qid: {qid}\n"

        q = ctx["question"]
        lines = [
            f"# Question: {q['qid']}",
            f"\n**Question:** {q['text']}",
            f"\n**Pattern:** {q['pattern']}  ",
            f"**Source:** {q['source']}",
            f"\n## Stances",
        ]

        for i, stance in enumerate(q['stances']):
            prior_pct = int(q['prior'][i] * 100)
            lines.append(f"- **Stance {i}** ({prior_pct}% prior): {stance}")

        if ctx["snapshots"]:
            lines.append(f"\n## Snapshots")
            for snap in ctx["snapshots"]:
                probs = snap["stance_probs"]
                lead = max(range(len(probs)), key=lambda i: probs[i])
                lead_pct = int(probs[lead] * 100)
                lines.append(
                    f"\n### Step {snap['step']} (Lead: Stance {lead} @ {lead_pct}%)"
                )
                lines.append(f"- VN Entropy: {snap['vn_entropy']:.3f}")
                lines.append(f"- Shannon Entropy: {snap['shannon_entropy']:.3f}")
                lines.append(f"- Purity: {snap['purity']:.3f}")
                lines.append(f"- Coherence L1: {snap['coherence_l1']:.3f}")

        if ctx["events"]:
            lines.append(f"\n## Events")
            for ev in ctx["events"]:
                lines.append(f"\n### {ev['type'].upper()}")
                if ev['argument_text']:
                    lines.append(f"- Argument: {ev['argument_text'][:100]}...")
                if ev['target_stance'] is not None:
                    lines.append(f"- Target Stance: {ev['target_stance']}")
                if ev['strength'] is not None:
                    lines.append(f"- Strength: {ev['strength']}")
                if ev['note']:
                    lines.append(f"- Note: {ev['note']}")
                lines.append(f"- Time: {ev['created_at']}")

        if ctx["open_questions"]:
            lines.append(f"\n## Open Questions")
            for oq in ctx["open_questions"]:
                lines.append(f"- {oq['text']} (since {oq['created_at']})")

        if ctx["conclusion"]:
            c = ctx["conclusion"]
            probs = c["final_probs"]
            lead = max(range(len(probs)), key=lambda i: probs[i])
            lead_pct = int(probs[lead] * 100)
            lines.append(f"\n## Conclusion")
            lines.append(f"- Final Stance: {lead} ({lead_pct}%)")
            lines.append(f"- Rationale: {c['rationale']}")

        return "\n".join(lines)


# -----------------------------------------------------------------------------
# Rho Round-trip Helpers (for BeliefState.to_dict/from_dict)
# -----------------------------------------------------------------------------

def rho_to_json(rho: list[list[complex]]) -> str:
    """Serialize density matrix to JSON."""
    serializable = [
        [{"re": c.real, "im": c.imag} for c in row]
        for row in rho
    ]
    return _json_dumps(serializable)


def rho_from_json(json_str: str) -> list[list[complex]]:
    """Deserialize density matrix from JSON."""
    data = _json_loads(json_str)
    return [[complex(c["re"], c["im"]) for c in row] for row in data]


# -----------------------------------------------------------------------------
# Main for testing
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_journal.db"
        journal = Journal(db_path)

        # Test 1: Start session
        session_id = journal.start_session({"user": "test"})
        print(f"Session: {session_id}")

        # Test 2: Add question
        q_id = journal.add_question(
            session_id, "test_q1",
            "What is the meaning of life?",
            ["42", "Nothing", "Subjective"],
            [0.3, 0.4, 0.3],
            "framing_first_last", "hand"
        )
        print(f"Question: {q_id}")

        # Test 3: Log snapshot
        rho = [[1.0, 0, 0], [0, 0.0, 0], [0, 0, 0.0]]
        snap_id = journal.log_snapshot(
            q_id, 0, rho, [0.3, 0.4, 0.3],
            0.0, 1.05, 0.34, 0.5
        )
        print(f"Snapshot: {snap_id}")

        # Test 4: Log update
        journal.log_update(
            snap_id, "arg1", "Life has no inherent meaning",
            "support", 1, 0.7,
            [0.3, 0.4, 0.3], [0.2, 0.6, 0.2],
            "Shifted toward nihilism"
        )

        # Test 5: Log collapse
        journal.log_collapse(snap_id, "Committed to nihilism")

        # Test 6: Add open question
        oq_id = journal.add_open_question(session_id, q_id, "But what about subjective meaning?")
        print(f"Open question: {oq_id}")

        # Test 7: Resolve open question
        journal.resolve_open_question(oq_id, "Subjective meaning is valid for the experiencer")

        # Test 8: Add conclusion
        journal.add_conclusion(q_id, 1, [0.1, 0.8, 0.1], "Arguments favored nihilism")

        # Test 9: Load context
        ctx = journal.load_context("test_q1", session_id)
        print(f"Context loaded: {len(ctx)} keys")

        # Test 10: Export markdown
        md = journal.export_markdown("test_q1", session_id)
        print(f"Markdown length: {len(md)}")
        print("\n--- Markdown Preview ---")
        print(md[:500] + "...")

        # Test 11: Rho round-trip
        json_str = rho_to_json(rho)
        rho_restored = rho_from_json(json_str)
        assert rho_restored == rho, "Rho round-trip failed"
        print("\nRho round-trip: OK")

        journal.close()
        print("\nAll tests passed!")
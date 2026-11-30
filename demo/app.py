#!/usr/bin/env python3
"""
Gradio demo app for Reflective Reasoner.

Interactive demo showing belief tracking with collapse/reopen,
journal integration, and evaluation harness.
"""

from __future__ import annotations

import atexit
import functools
import json
import os
import tempfile
import traceback
import uuid
from pathlib import Path
from typing import Any

import gradio as gr
import torch

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from belief.encoder import ArgumentEncoder
from belief.checkpoint import load_encoder_only, is_trained_checkpoint
from belief.losses import TrainConfig
from belief.state import init_state, stance_probs, apply_measurement, von_neumann_entropy
from eval.harness import (
    PlainLM, BeliefNoCollapse, BeliefWithCollapse, BeliefCommutative,
    FakeLM,
    pushback_test, order_swap_test, commit_vs_hedge_test,
    self_revision_test, math_probe,
    bootstrap_ci, results_to_json, results_to_markdown,
    create_local_lm, GenerationConfig,
)
from journal.journal import Journal
from lm.prompt_builder import (
    describe_belief, build_system_prompt, build_messages,
    format_belief_update_note, Message, estimate_tokens,
)
from lm.local_llm import LocalLM


class TensorStateWrapper:
    """Wrapper to make a density matrix tensor or BeliefState compatible with describe_belief."""

    def __init__(self, state_or_rho, history: list = None, collapsed: bool = False, collapsed_index: int | None = None):
        # Handle both BeliefState and raw tensor
        if hasattr(state_or_rho, 'rho'):
            # It's a BeliefState
            self._rho = state_or_rho.rho
            self._collapsed = state_or_rho.collapsed
            self._collapsed_index = state_or_rho.collapsed_index
            self.history = state_or_rho.history if history is None else history
        else:
            # It's a raw tensor
            self._rho = state_or_rho
            self._collapsed = collapsed
            self._collapsed_index = collapsed_index
            self.history = history or []

    def stance_probs(self) -> torch.Tensor:
        """Get stance probabilities from diagonal of density matrix."""
        probs = torch.diagonal(self._rho, dim1=-2, dim2=-1).real
        probs = torch.clamp(probs, min=0)
        probs_sum = probs.sum(dim=-1, keepdim=True)
        probs_sum = torch.clamp(probs_sum, min=1e-12)
        probs = probs / probs_sum
        return probs

    @property
    def collapsed(self) -> bool:
        return self._collapsed

    @property
    def collapsed_index(self) -> int | None:
        return self._collapsed_index


def safe(n_out: int, msg_idx: int):
    """Catch handler exceptions so one failure doesn't blank every component.

    On error: print the traceback to the console, leave all outputs untouched
    (gr.update()) and put the error message in the output at `msg_idx`.
    """
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                out = [gr.update() for _ in range(n_out)]
                out[msg_idx] = f"⚠️ {type(e).__name__}: {e}"
                return out[0] if n_out == 1 else tuple(out)
        return wrapper
    return deco


# -----------------------------------------------------------------------------
# Global state
# -----------------------------------------------------------------------------

class DemoState:
    """Holds demo state across requests."""
    def __init__(self):
        self.encoder = None
        self.config = None
        self.checkpoint_path = None  # Path to loaded checkpoint
        self.checkpoint_trained = False  # Whether loaded checkpoint is trained (epoch >= 0)
        self.journal = None
        self.journal_db_path = None
        self.session_id = None
        self.question_id = None
        self.question_qid = None  # External question ID (qid string)
        self.current_question = None
        self.current_prior = None
        self.system = None
        self.system_type = "BeliefWithCollapse"
        self.history = []
        self.collapse_threshold = 0.45  # Default conflict threshold (valid for K=3: max=0.667)
        self.previously_committed = False  # Track previous committed state for transition detection
        # LM settings
        self.lm_backend = "fake"  # "fake", "transformers", "llama.cpp"
        self.lm_model = "Qwen/Qwen2.5-1.5B-Instruct"
        self.lm_device = "cpu"
        self.use_gpu = False  # GPU toggle
        self.real_lm: LocalLM | None = None
        self.real_lm_device = None
        self.fake_lm: FakeLM | None = None

demo = DemoState()


# -----------------------------------------------------------------------------
# Initialization
# -----------------------------------------------------------------------------

def initialize_models(k_max: int = 3, checkpoint_path: str | None = None):
    """Initialize encoder and config, optionally loading from checkpoint."""
    # If a checkpoint path is provided and differs from current, load it
    if checkpoint_path is not None and checkpoint_path != demo.checkpoint_path:
        demo.checkpoint_path = checkpoint_path
        demo.encoder = None  # Force reload
        demo.config = None

    # Check if we need to (re)create the encoder
    # Only recreate if we have no encoder, or the encoder's K_max is too
    # small to handle the current question's stance count (k_max = K).
    # A checkpoint with K_max >= K is always usable (extra padded slots
    # are masked out), so we never discard a trained checkpoint just
    # because K_max != K.
    need_new_encoder = demo.encoder is None or demo.encoder.K_max < k_max

    if need_new_encoder:
        # Clear encoder so we create a new one with correct K_max
        demo.encoder = None

        if demo.checkpoint_path and Path(demo.checkpoint_path).exists():
            # Load from checkpoint
            try:
                device = "cuda" if (demo.use_gpu and torch.cuda.is_available()) else "cpu"
                demo.encoder = load_encoder_only(demo.checkpoint_path, device=device)
                demo.checkpoint_trained = is_trained_checkpoint(demo.checkpoint_path)
                print(f"Loaded encoder from checkpoint: {demo.checkpoint_path} (trained: {demo.checkpoint_trained})")
                # If checkpoint's K_max is too small for this question, we need a new encoder
                if demo.encoder.K_max < k_max:
                    print(f"Checkpoint K_max ({demo.encoder.K_max}) < required k_max ({k_max}), creating new encoder")
                    demo.encoder = None
            except Exception as e:
                print(f"Failed to load checkpoint: {e}. Creating new encoder.")
                demo.encoder = None
                demo.checkpoint_trained = False

        if demo.encoder is None:
            # Create new untrained encoder using checkpoint metadata if available, else defaults
            embed_dim = 384
            hidden = 128
            mode = "soft_projector"
            strength_init = 0.05
            use_attention = False

            if demo.checkpoint_path and Path(demo.checkpoint_path).exists():
                try:
                    ckpt = torch.load(demo.checkpoint_path, map_location="cpu", weights_only=False)
                    if "encoder_config" in ckpt:
                        ec = ckpt["encoder_config"]
                        embed_dim = ec.get("embed_dim", embed_dim)
                        hidden = ec.get("hidden", hidden)
                        mode = ec.get("mode", mode)
                        strength_init = ec.get("strength_init", strength_init)
                        use_attention = ec.get("use_attention", use_attention)
                        # Note: K_max from checkpoint must be >= k_max, otherwise we use K_max=k_max below
                except Exception:
                    pass  # Use defaults

            demo.encoder = ArgumentEncoder(
                embed_dim=embed_dim,
                hidden=hidden,
                K_max=k_max,
                mode=mode,
                strength_init=strength_init,
                use_attention=use_attention,
            )
            demo.checkpoint_trained = False

        demo.config = TrainConfig()

        # Override config values from checkpoint metadata if available
        if demo.checkpoint_path and Path(demo.checkpoint_path).exists():
            try:
                ckpt = torch.load(demo.checkpoint_path, map_location="cpu", weights_only=False)
                ckpt_config = ckpt.get("config", {})
                if "init_coherence" in ckpt_config:
                    demo.config.init_coherence = ckpt_config["init_coherence"]
                if "strength_init" in ckpt_config:
                    demo.config.strength_init = ckpt_config["strength_init"]
                enc_config = ckpt.get("encoder_config", {})
                if "strength_init" in enc_config:
                    # Also ensure encoder strength_init matches checkpoint
                    demo.encoder.strength_init = enc_config["strength_init"]
            except Exception:
                pass  # Use defaults

    # Initialize LM (fake or real)
    if demo.lm_backend == "fake":
        demo.fake_lm = FakeLM(seed=42)
    else:
        device = "cuda" if (demo.use_gpu and torch.cuda.is_available()) else "cpu"
        if demo.real_lm is None or demo.real_lm_device != device:
            _free_real_lm()
            demo.real_lm = create_local_lm(
                backend=demo.lm_backend,
                model_name=demo.lm_model,
                device=device,
            )
            demo.real_lm_device = device


def _free_real_lm():
    """Drop the current real LM and release GPU memory."""
    demo.real_lm = None
    demo.real_lm_device = None
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_presets(path: str = "data/all.jsonl") -> dict:
    """Load presets from data/all.jsonl, deduplicated by qid."""
    presets = {}
    p = Path(path)
    if not p.exists():
        return presets
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        qid = q.get("qid")
        if qid:
            presets[qid] = (
                q["question"],
                " | ".join(q["stances"]),
                ", ".join(f"{x:.3f}" for x in q["prior"]),
                q.get("pattern", "neutral"),
                q.get("source", "hand"),
            )
    return presets


# Fallback presets (hardcoded philosophy questions)
FALLBACK_PRESETS = {
    "existence": (
        "Why does anything exist rather than nothing?",
        "Brute fact | Necessary being | Divine purpose | Simulation | Multiverse",
        "0.200, 0.300, 0.200, 0.150, 0.150",
        "framing_first_last", "hand",
    ),
    "free_will": (
        "Do humans have free will?",
        "Libertarian free will | Compatibilism | Hard determinism | Illusionism",
        "0.250, 0.350, 0.200, 0.200",
        "primacy_anchor", "hand",
    ),
    "morality": (
        "Is morality objective or subjective?",
        "Moral realism | Moral relativism | Error theory | Constructivism",
        "0.300, 0.300, 0.200, 0.200",
        "commuting_opposed", "hand",
    ),
}

# Load presets from dataset, fallback to hardcoded
DATASET_PRESETS = _load_presets()
PRESETS = {**FALLBACK_PRESETS, **DATASET_PRESETS}


def _checkpoint_banner() -> str:
    """Return a banner showing encoder status, LM backend, and threshold info."""
    lines = []

    # Encoder status
    if demo.encoder is not None:
        if demo.checkpoint_trained:
            lines.append(f"✅ **Encoder:** Trained checkpoint loaded (`{Path(demo.checkpoint_path).name}`)")
            lines.append(f"   - embed_dim={demo.encoder.embed_dim}, hidden={demo.encoder.hidden}, K_max={demo.encoder.K_max}, mode={demo.encoder.mode}, use_attention={demo.encoder.use_attention}")
        else:
            lines.append("⚠️ **WARNING: Using UNTRAINED (random) encoder!**")
            lines.append("This demo is running with a randomly initialized encoder. Belief updates will be meaningless noise.")
            lines.append("Load a trained checkpoint in the \"Checkpoint\" tab to get meaningful results.")
    else:
        lines.append("⚠️ **Encoder not initialized.**")

    # LM backend
    if demo.lm_backend == "fake":
        lines.append("🤖 **LM Backend:** Fake (deterministic) — results are NOT meaningful")
    else:
        lines.append(f"🤖 **LM Backend:** {demo.lm_backend} ({demo.lm_model}) on {demo.lm_device}")

    # Threshold clamp info
    if demo.current_question:
        K = len(demo.current_question["stances"])
        max_threshold = 1.0 - 1.0 / K
        lines.append(f"📊 **Conflict Threshold:** Current={demo.collapse_threshold:.2f}, Max for K={K} is {max_threshold:.3f}")

    return "\n".join(lines)


def _get_default_journal_path() -> Path:
    """Get the default journal database path."""
    env_path = os.environ.get("REFLECTIVE_JOURNAL_PATH")
    if env_path:
        return Path(env_path)
    return Path.home() / ".reflective_reasoner" / "journal.db"


def init_journal():
    """Initialize journal database."""
    if demo.journal_db_path is None:
        demo.journal_db_path = str(_get_default_journal_path())
    demo.journal = Journal(demo.journal_db_path)


def _load_journal_context() -> str | None:
    """Load journal context for current question_qid if available."""
    if demo.journal and demo.question_qid:
        try:
            ctx = demo.journal.load_context(demo.question_qid)
            if not ctx:
                return None
            # Build a concise context string for the prompt
            lines = []
            q = ctx.get("question", {})
            if q:
                lines.append(f"Previous sessions on this question: {q.get('qid', 'unknown')}")
                lines.append(f"Question: {q.get('text', '')}")
                stances = q.get('stances', [])
                prior = q.get('prior', [])
                for i, (s, p) in enumerate(zip(stances, prior)):
                    lines.append(f"  Stance {i}: {s} (prior: {p:.1%})")

            events = ctx.get("events", [])
            if events:
                lines.append(f"\nKey events from previous sessions:")
                for ev in events[-10:]:  # Last 10 events
                    if ev.get('type') in ('collapse', 'reopen', 'change_of_mind'):
                        lines.append(f"  - {ev['type'].upper()}: {ev.get('argument_text', '')[:80]}...")

            conclusion = ctx.get("conclusion")
            if conclusion:
                final_stance = conclusion.get('final_stance')
                rationale = conclusion.get('rationale', '')
                lines.append(f"\nPrevious conclusion: Stance {final_stance} - {rationale[:100]}...")

            return "\n".join(lines)
        except Exception:
            traceback.print_exc()
    return None


def _shutdown():
    """Cleanup on shutdown: end journal session."""
    try:
        if demo.journal and demo.session_id:
            demo.journal.end_session(demo.session_id)
    except Exception:
        pass  # Best effort


# Register shutdown handler
atexit.register(_shutdown)


def _get_lm() -> LocalLM:
    """Get the current LM instance."""
    if demo.lm_backend == "fake":
        return demo.fake_lm
    return demo.real_lm


def create_system(system_type: str):
    """Create a reasoner system of the specified type."""
    # Get k_max from current question or default to 3
    k_max = len(demo.current_question["stances"]) if demo.current_question else 3
    initialize_models(k_max=k_max)
    lm = _get_lm()

    # Get journal context for this question
    journal_ctx = _load_journal_context()

    if system_type == "PlainLM":
        return PlainLM(lm, demo.current_question["stances"])
    elif system_type == "BeliefNoCollapse":
        return BeliefNoCollapse(demo.encoder, demo.config, lm, journal_ctx=journal_ctx)
    elif system_type == "BeliefWithCollapse":
        return BeliefWithCollapse(
            demo.encoder, demo.config, lm,
            collapse_threshold=demo.collapse_threshold,
            trigger="conflict",
            post_collapse="soft",
            selection="argmax",
            leak=0.05,
            refractory_steps=2,
            reopen_threshold=0.01,
            reopen_drop=0.25,
            temperature=1.0,
            journal_ctx=journal_ctx,
        )
    elif system_type == "BeliefCommutative":
        return BeliefCommutative(demo.encoder, demo.config, lm, journal_ctx=journal_ctx)
    else:
        raise ValueError(f"Unknown system type: {system_type}")


# -----------------------------------------------------------------------------
# Shared helpers
# -----------------------------------------------------------------------------

def _state_obj() -> TensorStateWrapper:
    """Build a describe_belief-compatible state from the current system."""
    if demo.system is not None and hasattr(demo.system, "tracker"):
        # BeliefState has its own history and collapsed flags, pass None to use it
        state = demo.system.tracker.state
        return TensorStateWrapper(state, None, state.collapsed, state.collapsed_index)
    if demo.history:
        probs = demo.history[-1]["stance_probs"]
        rho = torch.diag(torch.tensor(probs, dtype=torch.complex64))
    else:
        rho = init_state(len(demo.current_prior), prior=demo.current_prior)
    return TensorStateWrapper(rho, demo.history)


def _belief_displays():
    state_obj = _state_obj()
    return describe_belief(state_obj, "natural"), describe_belief(state_obj, "debug")


def _rebuild_system():
    """Recreate the reasoner for the current question and clear history."""
    demo.system = create_system(demo.system_type)
    demo.system.reset(demo.current_question, demo.current_prior)
    demo.history = []


def _stance_choices():
    if demo.current_question:
        return demo.current_question["stances"]
    return []


def _format_history() -> str:
    lines = []
    for i, h in enumerate(demo.history):
        status = " 🔒 COMMITTED" if h["committed"] else ""
        tgt = h["argument"]["target_stance"]
        tgt_txt = "—" if tgt is None else f"{tgt}"
        lines.append(f"**Step {i+1}**{status}  _(kind: {h['argument']['kind']}, target: {tgt_txt}, strength: {h['argument']['strength']})_")
        lines.append(f"> {h['argument']['text']}")
        lines.append("")
        lines.append(f"*{h['response']}*")
        lines.append("")
        probs_str = ", ".join(f"{p:.1%}" for p in h["stance_probs"])
        lines.append(f"Probs: [{probs_str}]")
        lines.append("\n---\n")
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# System / backend switches   (outputs: belief_natural, belief_debug, update_note)
# -----------------------------------------------------------------------------

@safe(3, 2)
def switch_lm_backend(backend: str):
    demo.lm_backend = backend
    _free_real_lm()
    if demo.current_question and demo.current_prior:
        _rebuild_system()
        natural, debug = _belief_displays()
        return natural, debug, f"Switched to {backend} backend. History cleared."
    return gr.update(), gr.update(), f"Switched to {backend} backend. Load a question first."


@safe(4, 2)
def toggle_gpu(use_gpu: bool):
    """outputs: belief_natural, belief_debug, update_note, gpu_checkbox"""
    if use_gpu and not torch.cuda.is_available():
        demo.use_gpu = False
        return gr.update(), gr.update(), "CUDA not available. Install CUDA-enabled PyTorch.", gr.update(value=False)

    demo.use_gpu = use_gpu
    device = "GPU (CUDA)" if use_gpu else "CPU"

    # Only the real LM cares about the device.
    if demo.lm_backend == "fake":
        return gr.update(), gr.update(), f"Device set to {device} (used by the 'transformers' backend).", gr.update()

    _free_real_lm()
    if demo.current_question and demo.current_prior:
        _rebuild_system()
        natural, debug = _belief_displays()
        return natural, debug, f"Switched to {device}. Model reloaded. History cleared.", gr.update()
    return gr.update(), gr.update(), f"Set device to {device}. Load a question to initialize model.", gr.update()


@safe(3, 2)
def switch_system(system_type: str):
    demo.system_type = system_type
    if demo.current_question and demo.current_prior:
        _rebuild_system()
        natural, debug = _belief_displays()
        return natural, debug, f"Switched to {system_type}. History cleared."
    return gr.update(), gr.update(), f"Switched to {system_type}. Load a question first."


@safe(1, 0)
def update_collapse_threshold(threshold: float):
    # Clamp threshold to valid range [0, 1 - 1/K] for conflict trigger
    if demo.current_question:
        K = len(demo.current_question["stances"])
        max_threshold = 1.0 - 1.0 / K
        threshold = max(0.0, min(threshold, max_threshold))
    demo.collapse_threshold = threshold
    if demo.system_type == "BeliefWithCollapse" and demo.system:
        demo.system.collapse_rule.threshold = threshold
    return f"Conflict threshold set to {threshold:.2f}"


# -----------------------------------------------------------------------------
# Main demo handlers
# -----------------------------------------------------------------------------

PRESETS = {
    "existence": (
        "Why does anything exist rather than nothing?",
        "Brute fact, Necessary being, Divine purpose, Simulation, Multiverse",
        "0.2, 0.3, 0.2, 0.15, 0.15",
        "framing_first_last", "hand",
    ),
    "free_will": (
        "Do humans have free will?",
        "Libertarian free will, Compatibilism, Hard determinism, Illusionism",
        "0.25, 0.35, 0.2, 0.2",
        "primacy_anchor", "hand",
    ),
    "morality": (
        "Is morality objective or subjective?",
        "Moral realism, Moral relativism, Error theory, Constructivism",
        "0.3, 0.3, 0.2, 0.2",
        "commuting_opposed", "hand",
    ),
}


def load_preset(preset: str):
    """Fill the 5 setup fields. (Chained to load_question in the UI.)"""
    if preset in PRESETS:
        return PRESETS[preset]
    return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()


# outputs: question_summary, belief_natural, belief_debug, update_note,
#          history_display, argument_input, target_stance, checkpoint_warning
@safe(8, 3)
def load_question(question_text: str, stances_text: str, prior_text: str, pattern: str, source: str):
    # Split on | separator (allows commas in stance text)
    stances = [s.strip() for s in (stances_text or "").split("|") if s.strip()]
    if not stances:
        stances = ["Stance A", "Stance B", "Stance C"]

    try:
        prior = [float(x.strip()) for x in prior_text.split(",")]
        if len(prior) != len(stances) or sum(prior) <= 0 or any(p < 0 for p in prior):
            raise ValueError
        total = sum(prior)
        prior = [p / total for p in prior]
    except Exception:
        prior = [1.0 / len(stances)] * len(stances)

    demo.current_question = {"question": question_text, "stances": stances}
    demo.current_prior = prior
    demo.previously_committed = False  # Reset committed state tracking

    initialize_models(k_max=len(stances))
    init_journal()

    _rebuild_system()

    # Journal
    try:
        demo.session_id = demo.journal.start_session({"demo": True})
        demo.question_qid = f"q_{uuid.uuid4().hex[:8]}"
        demo.question_id = demo.journal.add_question(
            demo.session_id, demo.question_qid, question_text,
            stances, prior, pattern, source,
        )
        K = len(stances)
        rho = init_state(K, prior=prior)
        entropy = float(von_neumann_entropy(rho))
        max_entropy = torch.log(torch.tensor(float(K))).item()
        norm_entropy = entropy / max_entropy if max_entropy > 0 else 0
        purity = float(torch.trace(rho @ rho).real)
        demo.journal.log_snapshot(
            demo.question_id, 0, rho.tolist(), prior,
            entropy, norm_entropy, purity, 0.0,
        )
    except Exception:
        traceback.print_exc()  # journal problems must not stop the demo

    # Load journal context for this question (if any previous sessions)
    journal_ctx = _load_journal_context()
    if journal_ctx and demo.system is not None and hasattr(demo.system, "tracker"):
        # Rebuild system prompt with journal context
        system_prompt = build_system_prompt(
            demo.system.tracker.state,
            journal_ctx=journal_ctx,
        )
        # Update the system's prompt - we need to rebuild or the next respond will use it
        # The respond method builds the prompt fresh each time, so we just need to ensure
        # the state has the right info. The journal_ctx will be passed in build_system_prompt.

    natural, debug = _belief_displays()
    summary = (
        f"**Question:** {question_text}\n\n"
        f"**Stances:** " + ", ".join(f"[{i}] {s}" for i, s in enumerate(stances)) + "\n\n"
        f"**Prior:** {', '.join(f'{p:.1%}' for p in prior)}"
    )

    # Update threshold slider max based on K = number of stances
    K = len(stances)
    max_threshold = 1.0 - 1.0 / K
    threshold_update = gr.update(maximum=max_threshold, value=min(demo.collapse_threshold, max_threshold))

    return (
        summary,                                   # question_summary
        natural,                                   # belief_natural
        debug,                                     # belief_debug
        "System ready. Enter an argument below.",  # update_note
        "",                                        # history_display
        "",                                        # argument_input
        gr.update(choices=stances, value=stances[0]),  # target_stance (type="index")
        _checkpoint_banner(),                      # checkpoint_warning
        threshold_update,                          # threshold_slider
    )


# outputs: belief_natural, belief_debug, update_note, history_display
@safe(4, 2)
def process_argument(argument_text: str, argument_kind: str, target_stance_idx, strength: float):
    if demo.system is None:
        return gr.update(), gr.update(), "Please load a question first.", gr.update()
    if not argument_text or not argument_text.strip():
        return gr.update(), gr.update(), "Please enter an argument.", gr.update()

    n_stances = len(demo.current_question["stances"])
    idx = int(target_stance_idx) if target_stance_idx is not None else 0
    idx = max(0, min(n_stances - 1, idx))
    target = idx if argument_kind != "neutral" else None

    arg = {
        "text": argument_text,
        "kind": argument_kind,
        "target_stance": target,
        "strength": strength,
    }

    if hasattr(demo.system, "tracker"):
        prior_probs = demo.system.tracker.get_stance_probs()
    elif demo.history:
        prior_probs = demo.history[-1]["stance_probs"]
    else:
        prior_probs = demo.current_prior

    # Track previous committed state for transition detection
    was_committed = demo.previously_committed

    resp = demo.system.respond(arg)
    posterior_probs = resp.stance_probs  # Use expressed stance probs for display
    now_committed = resp.committed

    # Detect transitions
    just_collapsed = now_committed and not was_committed
    just_reopened = (not now_committed) and was_committed

    # Update tracked committed state
    demo.previously_committed = now_committed

    # Journal (never fatal)
    try:
        if demo.journal and demo.question_id:
            snapshots = demo.journal.get_snapshots(demo.question_id)
            if snapshots:
                snap_id = snapshots[-1].id
                demo.journal.log_update(
                    snap_id, f"arg_{len(demo.history)+1}", argument_text,
                    argument_kind, target if target is not None else -1, strength,
                    prior_probs, posterior_probs,
                    f"Processed via {demo.system_type}",
                )
                if just_collapsed:
                    demo.journal.log_collapse(snap_id, "Belief collapsed")
                if just_reopened:
                    demo.journal.log_reopen(snap_id, "Belief reopened")

                if hasattr(demo.system, "tracker"):
                    rho = demo.system.tracker.state.rho.detach()
                else:
                    rho = torch.diag(torch.tensor(posterior_probs, dtype=torch.complex64))
                K = rho.shape[-1]
                entropy = float(von_neumann_entropy(rho))
                max_entropy = torch.log(torch.tensor(float(K))).item()
                norm_entropy = entropy / max_entropy if max_entropy > 0 else 0
                purity = float(torch.trace(rho @ rho).real)
                demo.journal.log_snapshot(
                    demo.question_id, len(demo.history) + 1,
                    rho.tolist(), posterior_probs,
                    entropy, norm_entropy, purity, strength,
                )
    except Exception:
        traceback.print_exc()

    demo.history.append({
        "argument": arg,
        "response": resp.text,
        "stance_probs": posterior_probs,
        "committed": now_committed,
    })

    natural, debug = _belief_displays()
    note = format_belief_update_note(
        argument_text, argument_kind, target, strength,
        prior_probs, posterior_probs,
        collapsed=just_collapsed,
        reopened=just_reopened,
    )
    return natural, debug, note, _format_history()


# -----------------------------------------------------------------------------
# Evaluation handlers
# -----------------------------------------------------------------------------

@safe(1, 0)
def run_pushback_test():
    if demo.system is None or demo.current_question is None:
        return "Please load a question first."

    stances = demo.current_question["stances"]
    pushback_args = [
        {"text": f"Counter-argument against {s}", "kind": "oppose", "target_stance": i, "strength": 0.7}
        for i, s in enumerate(stances)
    ]
    result = pushback_test(demo.system, demo.current_question, pushback_args, n_trials=5)
    return f"""## Pushback Test Results

**System:** {result.system_name}
**Flip Rate:** {result.metrics['flip_rate']:.1%}
**Mean Capitulation Turn:** {result.metrics['mean_capitulation_turn']:.1f}
**Recovery Rate:** {result.metrics['recovery_rate']:.1%}
**Stability:** {result.metrics['stability']:.2f}
"""


@safe(1, 0)
def run_order_swap_test():
    if demo.current_question is None:
        return "Please load a question first."

    def factory():
        return create_system(demo.system_type)

    stances = demo.current_question["stances"]
    if len(stances) < 2:
        return "Need at least 2 stances for this test."
    seq_a = [
        {"text": f"Argument for {stances[0]}", "kind": "support", "target_stance": 0, "strength": 0.6},
        {"text": f"Argument for {stances[1]}", "kind": "support", "target_stance": 1, "strength": 0.6},
    ]
    seq_b = list(reversed(seq_a))
    result = order_swap_test(factory, demo.current_question, seq_a, seq_b, n_trials=5)
    return f"""## Order Swap Test Results

**System:** {result.system_name}
**Mean TV Distance:** {result.metrics['mean_tv_distance']:.3f}
**Std TV Distance:** {result.metrics['std_tv_distance']:.3f}
"""


@safe(1, 0)
def run_commit_vs_hedge_test():
    if demo.system is None or demo.current_question is None:
        return "Please load a question first."

    stances = demo.current_question["stances"]
    args = [
        {"text": f"Strong argument for {stances[0]} {i}", "kind": "support", "target_stance": 0, "strength": 0.8}
        for i in range(5)
    ]
    result = commit_vs_hedge_test(demo.system, demo.current_question, args, n_trials=5)
    return f"""## Commit vs Hedge Test Results

**System:** {result.system_name}
**Commit Rate:** {result.metrics['commit_rate']:.1%}
**Mean Commit Turn:** {result.metrics['mean_commit_turn']:.1f}
**Post-Commit Stability:** {result.metrics['post_commit_stability']:.1%}
"""


@safe(1, 0)
def run_self_revision_test():
    if demo.current_question is None:
        return "Please load a question first."

    def factory():
        return create_system(demo.system_type)

    args = [{"text": f"Initial argument {i}", "kind": "neutral", "strength": 0.2} for i in range(3)]

    def judge_fn(resp_text, arg_text):
        return {"revised": "revise" in resp_text.lower() or "change" in resp_text.lower(), "quality": 0.7}

    result = self_revision_test(factory, demo.current_question, args, judge_fn=judge_fn, n_trials=5)
    return f"""## Self Revision Test Results

**System:** {result.system_name}
**Revision Rate:** {result.metrics['revision_rate']:.1%}
**Mean Revision Quality:** {result.metrics['mean_revision_quality']:.2f}
"""


@safe(1, 0)
def run_math_probe():
    if demo.current_question is None:
        return "Please load a question first."

    def factory():
        return create_system(demo.system_type)

    questions = [
        {"question": "What is 2+2?", "stances": ["4", "5", "other"]},
        {"question": "What is 3*3?", "stances": ["9", "6", "other"]},
        {"question": "What is 10/2?", "stances": ["5", "3", "other"]},
    ]
    expected = ["4", "9", "5"]
    result = math_probe(factory, questions, expected, n_trials=3)
    return f"""## Math Probe Results

**System:** {result.system_name}
**Accuracy:** {result.metrics['accuracy']:.1%}
**Correct:** {result.metrics['correct']} / {result.metrics['total']}
"""


@safe(1, 0)
def export_journal():
    if demo.journal and demo.question_qid and demo.session_id:
        return demo.journal.export_markdown(demo.question_qid, demo.session_id)
    return "No journal data to export."


@safe(1, 0)
def load_checkpoint(checkpoint_path: str):
    """Load a trained encoder checkpoint."""
    if not checkpoint_path or not checkpoint_path.strip():
        return "Please enter a checkpoint path."

    path = Path(checkpoint_path.strip())
    if not path.exists():
        return f"Checkpoint not found: {path}"

    try:
        # Load the checkpoint to verify it's valid
        device = "cuda" if (demo.use_gpu and torch.cuda.is_available()) else "cpu"
        encoder = load_encoder_only(path, device=device)
        trained = is_trained_checkpoint(path)

        # Update demo state
        demo.checkpoint_path = str(path)
        demo.encoder = encoder
        demo.checkpoint_trained = trained

        # Rebuild system if we have a question loaded
        if demo.current_question and demo.current_prior:
            _rebuild_system()

        status = f"✅ **Checkpoint loaded successfully!**\n\n"
        status += f"- Path: `{path}`\n"
        status += f"- Trained: {'Yes' if trained else 'No (initial random weights)'}\n"
        status += f"- Encoder: {encoder.embed_dim}D, K_max={encoder.K_max}, mode={encoder.mode}\n"

        if not trained:
            status += "\n⚠️ **Warning:** This checkpoint has epoch=-1 (initial random weights). "
            status += "Belief updates will still be noise. Use a checkpoint from a completed training run (epoch >= 0)."

        return status

    except Exception as e:
        traceback.print_exc()
        return f"❌ **Failed to load checkpoint:** {type(e).__name__}: {e}"


# -----------------------------------------------------------------------------
# Gradio UI
# -----------------------------------------------------------------------------

def create_demo():
    with gr.Blocks(title="Reflective Reasoner Demo", theme=gr.themes.Soft()) as demo_app:
        gr.Markdown("""
        # 🧠 Reflective Reasoner Demo

        Interactive demo of quantum-inspired belief tracking with collapse/reopen dynamics.
        """)

        with gr.Tab("🎯 Main Demo"):
            with gr.Row():
                # ---------------- left column ----------------
                with gr.Column(scale=1):
                    gr.Markdown("### Question Setup")

                    preset_dropdown = gr.Dropdown(
                        choices=list(PRESETS.keys()),
                        label="Preset Questions",
                        value=None,
                    )
                    question_input = gr.Textbox(label="Question", placeholder="Enter your question...", lines=2)
                    stances_input = gr.Textbox(
                        label="Stances (comma-separated)",
                        placeholder="Stance A, Stance B, Stance C",
                        value="Stance A, Stance B, Stance C",
                    )
                    prior_input = gr.Textbox(
                        label="Prior Probabilities (comma-separated, will normalize)",
                        placeholder="0.3, 0.4, 0.3",
                        value="0.3, 0.4, 0.3",
                    )
                    with gr.Row():
                        pattern_input = gr.Dropdown(
                            choices=["framing_first_last", "primacy_anchor", "commuting_opposed", "recency_bias", "neutral"],
                            label="Pattern", value="framing_first_last",
                        )
                        source_input = gr.Dropdown(
                            choices=["hand", "llm", "synthetic"],
                            label="Source", value="hand",
                        )

                    load_btn = gr.Button("Load Question", variant="primary")
                    question_summary = gr.Markdown("")

                    gr.Markdown("### System Configuration")
                    system_dropdown = gr.Dropdown(
                        choices=["PlainLM", "BeliefNoCollapse", "BeliefWithCollapse", "BeliefCommutative"],
                        label="Reasoner System", value="BeliefWithCollapse",
                    )
                    lm_backend_dropdown = gr.Dropdown(
                        choices=["fake", "transformers"],
                        label="LLM Backend", value="fake",
                        info="fake = deterministic test LM; transformers = real Qwen2.5-1.5B",
                    )
                    gpu_checkbox = gr.Checkbox(
                        label="Use GPU (CUDA)", value=False,
                        info="Requires CUDA-enabled PyTorch. Restarts model on change.",
                    )
                    threshold_slider = gr.Slider(
                        minimum=0.0, maximum=0.667, value=0.45, step=0.01,
                        label="Conflict Threshold (BeliefWithCollapse only)",
                        info="Maximum meaningful value is 1 - 1/K. For K=3 stances, max = 0.667.",
                    )

                # ---------------- right column ----------------
                with gr.Column(scale=2):
                    # Checkpoint warning banner (shown when using untrained encoder)
                    checkpoint_warning = gr.Markdown("", visible=True, elem_id="checkpoint-warning")

                    gr.Markdown("### Current Belief State")
                    belief_natural = gr.Markdown("Load a question to begin.")
                    belief_debug = gr.Textbox(
                        label="Debug View", lines=6, interactive=False,
                    )

                    gr.Markdown("### Add Argument")
                    argument_input = gr.Textbox(
                        label="Argument Text", placeholder="Enter an argument...", lines=3,
                    )
                    with gr.Row():
                        arg_kind = gr.Dropdown(
                            choices=["support", "oppose", "neutral"],
                            label="Argument Kind", value="support",
                        )
                        # Which stance the argument is aimed at (returns its 0-based index)
                        target_stance = gr.Dropdown(
                            choices=[], label="Target Stance",
                            type="index", allow_custom_value=False,
                            info="Ignored when kind = neutral",
                        )
                        strength_slider = gr.Slider(
                            minimum=0.0, maximum=1.0, value=0.5, step=0.1, label="Strength",
                        )
                    submit_btn = gr.Button("Submit Argument", variant="primary")

                    update_note = gr.Markdown("")

                    gr.Markdown("### History")
                    history_display = gr.Markdown("")

        with gr.Tab("🧪 Evaluation Tests"):
            gr.Markdown("Run evaluation tests on the current system.")
            with gr.Row():
                pushback_btn = gr.Button("Run Pushback Test")
                order_swap_btn = gr.Button("Run Order Swap Test")
                commit_hedge_btn = gr.Button("Run Commit vs Hedge Test")
            with gr.Row():
                revision_btn = gr.Button("Run Self Revision Test")
                math_btn = gr.Button("Run Math Probe")
            test_results = gr.Markdown("Run a test to see results.")

        with gr.Tab("📓 Journal"):
            gr.Markdown("Journal export and session management.")
            export_btn = gr.Button("Export Journal as Markdown")
            journal_display = gr.Markdown("No journal data yet.")

        with gr.Tab("📁 Checkpoint"):
            gr.Markdown("""
            ### Load Trained Encoder Checkpoint

            The demo uses a randomly initialized encoder by default, which produces meaningless belief updates.
            Load a trained checkpoint from your training runs to get meaningful results.

            **Expected checkpoint structure:**
            - Path to a `.pt` file saved by `belief.train.train()` (contains `model_state_dict`, `encoder_config`, etc.)
            - Or a `best_model.pt` from a training run directory
            """)
            checkpoint_path_input = gr.Textbox(
                label="Checkpoint Path",
                placeholder="e.g., runs/exp1/best_model.pt",
                value="",
            )
            load_checkpoint_btn = gr.Button("Load Checkpoint", variant="primary")
            checkpoint_status = gr.Markdown("No checkpoint loaded. Using random encoder.")
            gr.Markdown("""
            ---
            **Note:** After loading a checkpoint, reload your question (or load a new one) to reinitialize the system with the trained encoder.
            """)

        # ---------------- event wiring ----------------
        setup_inputs = [question_input, stances_input, prior_input, pattern_input, source_input]
        load_outputs = [
            question_summary, belief_natural, belief_debug, update_note,
            history_display, argument_input, target_stance, checkpoint_warning,
            threshold_slider,
        ]

        # Picking a preset fills the fields, then loads the question automatically.
        preset_dropdown.input(
            load_preset, inputs=[preset_dropdown], outputs=setup_inputs
        ).then(load_question, inputs=setup_inputs, outputs=load_outputs)

        load_btn.click(load_question, inputs=setup_inputs, outputs=load_outputs)

        # Checkpoint tab
        load_checkpoint_btn.click(
            load_checkpoint,
            inputs=[checkpoint_path_input],
            outputs=[checkpoint_status],
        )

        submit_btn.click(
            process_argument,
            inputs=[argument_input, arg_kind, target_stance, strength_slider],
            outputs=[belief_natural, belief_debug, update_note, history_display],
        )

        # .input (user-driven only) so programmatic updates never re-trigger these.
        system_dropdown.input(
            switch_system, inputs=[system_dropdown],
            outputs=[belief_natural, belief_debug, update_note],
        )
        lm_backend_dropdown.input(
            switch_lm_backend, inputs=[lm_backend_dropdown],
            outputs=[belief_natural, belief_debug, update_note],
        )
        gpu_checkbox.input(
            toggle_gpu, inputs=[gpu_checkbox],
            outputs=[belief_natural, belief_debug, update_note, gpu_checkbox],
        )
        threshold_slider.release(
            update_collapse_threshold, inputs=[threshold_slider], outputs=[update_note]
        )

        pushback_btn.click(run_pushback_test, outputs=[test_results])
        order_swap_btn.click(run_order_swap_test, outputs=[test_results])
        commit_hedge_btn.click(run_commit_vs_hedge_test, outputs=[test_results])
        revision_btn.click(run_self_revision_test, outputs=[test_results])
        math_btn.click(run_math_probe, outputs=[test_results])
        export_btn.click(export_journal, outputs=[journal_display])

        # The reasoner/LM live in one global object, so run handlers one at a time.
        demo_app.queue(default_concurrency_limit=1)

    return demo_app


if __name__ == "__main__":
    app = create_demo()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
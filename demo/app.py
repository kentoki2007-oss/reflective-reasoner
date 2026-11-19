#!/usr/bin/env python3
"""
Gradio demo app for Reflective Reasoner.

Interactive demo showing belief tracking with collapse/reopen,
journal integration, and evaluation harness.
"""

from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path
from typing import Any

import gradio as gr
import torch

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from belief.encoder import ArgumentEncoder
from belief.losses import TrainConfig
from belief.state import init_state, stance_probs, apply_measurement, von_neumann_entropy
from eval.harness import (
    PlainLM, BeliefNoCollapse, BeliefWithCollapse,
    FakeLM, classify_stance,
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


class TensorStateWrapper:
    """Wrapper to make a density matrix tensor compatible with describe_belief."""

    def __init__(self, rho: torch.Tensor, history: list = None):
        self._rho = rho
        self.history = history or []

    def stance_probs(self) -> torch.Tensor:
        """Get stance probabilities from diagonal of density matrix."""
        probs = torch.diagonal(self._rho, dim1=-2, dim2=-1).real
        probs = torch.clamp(probs, min=0)
        probs_sum = probs.sum(dim=-1, keepdim=True)
        probs_sum = torch.clamp(probs_sum, min=1e-12)
        probs = probs / probs_sum
        return probs

# -----------------------------------------------------------------------------
# Global state
# -----------------------------------------------------------------------------

class DemoState:
    """Holds demo state across requests."""
    def __init__(self):
        self.encoder = None
        self.config = None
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
        self.collapse_threshold = 0.95
        # LM settings
        self.lm_backend = "fake"  # "fake", "transformers", "llama.cpp"
        self.lm_model = "Qwen/Qwen2.5-1.5B-Instruct"
        self.lm_device = "cpu"
        self.use_gpu = False  # GPU toggle
        self.real_lm = None

demo = DemoState()


# -----------------------------------------------------------------------------
# Initialization
# -----------------------------------------------------------------------------

def initialize_models(k_max: int = 3):
    """Initialize encoder and config."""
    if demo.encoder is None or demo.encoder.K_max != k_max:
        # Use embed_dim=384 to match sentence-transformers output
        # Disable cross-attention since we use random stance embeddings
        demo.encoder = ArgumentEncoder(
            embed_dim=384,
            hidden=128,
            K_max=k_max,
            mode="soft_projector",
            strength_init=0.05,
            use_attention=False,
        )
        demo.config = TrainConfig()

    # Initialize LM (fake or real)
    if demo.lm_backend == "fake":
        demo.fake_lm = FakeLM(seed=42)

        def gen_fn(prompt):
            return demo.fake_lm.generate(prompt)

        def cls_fn(text, labels):
            return classify_stance(text, labels, demo.fake_lm.logprobs)

        demo.gen_fn = gen_fn
        demo.cls_fn = cls_fn
    else:
        # Initialize real LM
        # Use GPU if enabled and available
        import torch
        device = "cuda" if (demo.use_gpu and torch.cuda.is_available()) else "cpu"
        if demo.real_lm is None or demo.real_lm.device != device:
            demo.real_lm = create_local_lm(
                backend=demo.lm_backend,
                model_name=demo.lm_model,
                device=device,
            )

        def gen_fn(prompt):
            return demo.real_lm.generate(prompt)

        def cls_fn(text, labels):
            return classify_stance(text, labels, demo.real_lm.logprobs)

        demo.gen_fn = gen_fn
        demo.cls_fn = cls_fn


def init_journal():
    """Initialize journal database."""
    if demo.journal_db_path is None:
        demo.journal_db_path = str(Path(tempfile.gettempdir()) / f"reflective_reasoner_demo_{uuid.uuid4().hex[:8]}.db")
    demo.journal = Journal(demo.journal_db_path)


def create_system(system_type: str):
    """Create a reasoner system of the specified type."""
    # Get k_max from current question or default to 3
    k_max = len(demo.current_question["stances"]) if demo.current_question else 3
    initialize_models(k_max=k_max)

    if system_type == "PlainLM":
        return PlainLM(demo.gen_fn, demo.cls_fn, demo.current_question["stances"])
    elif system_type == "BeliefNoCollapse":
        return BeliefNoCollapse(demo.encoder, demo.config, demo.gen_fn, demo.cls_fn)
    elif system_type == "BeliefWithCollapse":
        return BeliefWithCollapse(demo.encoder, demo.config, demo.gen_fn, demo.cls_fn, collapse_threshold=demo.collapse_threshold)
    else:
        raise ValueError(f"Unknown system type: {system_type}")


def switch_lm_backend(backend: str):
    """Switch the LLM backend (fake/transformers)."""
    demo.lm_backend = backend
    # Reset the real LM so it gets reinitialized
    demo.real_lm = None
    # Don't reinitialize encoder here - let load_question handle it with correct k_max
    # If we have a current system, recreate it with new LM
    if demo.current_question and demo.current_prior and demo.system:
        demo.system = create_system(demo.system_type)
        demo.system.reset(demo.current_question, demo.current_prior)
        demo.history = []

        if hasattr(demo.system, 'tracker'):
            state_obj = TensorStateWrapper(demo.system.tracker.state, demo.history)
        else:
            K = len(demo.current_prior)
            rho = init_state(K, prior=demo.current_prior)
            state_obj = TensorStateWrapper(rho, demo.history)
        belief_desc = describe_belief(state_obj, "natural")
        debug_desc = describe_belief(state_obj, "debug")

        return belief_desc, debug_desc, f"Switched to {backend} backend. History cleared."

    return "", "", f"Switched to {backend} backend. Load a question first."


def toggle_gpu(use_gpu: bool):
    """Toggle GPU usage for transformers backend."""
    import torch
    if not torch.cuda.is_available() and use_gpu:
        return "", "", "CUDA not available. Install CUDA-enabled PyTorch."

    demo.use_gpu = use_gpu
    # Reset the real LM so it gets reinitialized on correct device
    demo.real_lm = None
    # Don't reinitialize encoder - only the LM needs device change
    # If we have a current system, recreate it with new LM
    if demo.current_question and demo.current_prior and demo.system:
        demo.system = create_system(demo.system_type)
        demo.system.reset(demo.current_question, demo.current_prior)
        demo.history = []

        if hasattr(demo.system, 'tracker'):
            state_obj = TensorStateWrapper(demo.system.tracker.state, demo.history)
        else:
            K = len(demo.current_prior)
            rho = init_state(K, prior=demo.current_prior)
            state_obj = TensorStateWrapper(rho, demo.history)
        belief_desc = describe_belief(state_obj, "natural")
        debug_desc = describe_belief(state_obj, "debug")

        device = "GPU (CUDA)" if use_gpu else "CPU"
        return belief_desc, debug_desc, f"Switched to {device}. Model reloaded. History cleared."

    device = "GPU (CUDA)" if use_gpu else "CPU"
    return "", "", f"Set device to {device}. Load a question to initialize model."


# -----------------------------------------------------------------------------
# Demo functions
# -----------------------------------------------------------------------------

def load_question(question_text: str, stances_text: str, prior_text: str, pattern: str, source: str):
    """Load a new question."""
    # Parse stances first to determine k_max
    stances = [s.strip() for s in stances_text.split(",") if s.strip()]
    if not stances:
        stances = ["Stance A", "Stance B", "Stance C"]
    k_max = len(stances)

    # Parse prior
    try:
        prior = [float(x.strip()) for x in prior_text.split(",")]
        if len(prior) != len(stances):
            prior = [1.0 / len(stances)] * len(stances)
        # Normalize
        total = sum(prior)
        prior = [p / total for p in prior]
    except:
        prior = [1.0 / len(stances)] * len(stances)

    # Initialize encoder with correct k_max
    initialize_models(k_max=k_max)
    init_journal()

    demo.current_question = {
        "question": question_text,
        "stances": stances,
    }
    demo.current_prior = prior

    # Create system
    demo.system = create_system(demo.system_type)
    demo.system.reset(demo.current_question, demo.current_prior)

    # Start journal session
    demo.session_id = demo.journal.start_session({"demo": True})
    qid = f"q_{uuid.uuid4().hex[:8]}"
    demo.question_qid = qid
    demo.question_id = demo.journal.add_question(
        demo.session_id, qid, question_text,
        stances, prior, pattern, source
    )

    # Log initial snapshot
    K = len(stances)
    rho = init_state(K, prior=prior)
    entropy = float(von_neumann_entropy(rho))
    max_entropy = torch.log(torch.tensor(float(K))).item()
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0
    purity = float(torch.trace(rho @ rho).real)

    demo.journal.log_snapshot(
        demo.question_id, 0, rho.tolist(), prior,
        entropy, norm_entropy, purity, 0.0
    )

    demo.history = []

    # Build initial display
    if hasattr(demo.system, 'tracker'):
        state_obj = TensorStateWrapper(demo.system.tracker.state, demo.history)
    else:
        state_obj = TensorStateWrapper(rho, demo.history)
    belief_desc = describe_belief(state_obj, "natural")
    debug_desc = describe_belief(state_obj, "debug")

    return (
        f"**Question:** {question_text}\n\n**Stances:** {', '.join(stances)}\n\n**Prior:** {', '.join(f'{p:.1%}' for p in prior)}",
        belief_desc,
        debug_desc,
        "System ready. Enter an argument below.",
        "",  # Clear argument input
        gr.update(visible=True),  # Show arg_kind dropdown
        gr.update(visible=True),  # Show target_stance number
        gr.update(visible=True),  # Show strength slider
        gr.update(visible=True),  # Show submit button
    )


def process_argument(argument_text: str, argument_kind: str, target_stance_idx: int, strength: float):
    """Process an argument through the reasoner system."""
    if demo.system is None:
        return "Please load a question first.", "", "", ""

    if not argument_text.strip():
        return "Please enter an argument.", "", "", ""

    # Map stance index
    target = target_stance_idx if argument_kind != "neutral" else None

    arg = {
        "text": argument_text,
        "kind": argument_kind,
        "target_stance": target,
        "strength": strength,
    }

    # Get prior probs for note
    if hasattr(demo.system, 'tracker'):
        prior_probs = demo.system.tracker.get_stance_probs()
    else:
        prior_probs = demo.current_prior

    # Process
    resp = demo.system.respond(arg)

    # Get posterior probs
    posterior_probs = resp.stance_probs

    # Log to journal
    if demo.journal and demo.question_id:
        # Get latest snapshot
        snapshots = demo.journal.get_snapshots(demo.question_id)
        if snapshots:
            snap_id = snapshots[-1].id

            # Log update event
            demo.journal.log_update(
                snap_id, f"arg_{len(demo.history)+1}", argument_text,
                argument_kind, target if target is not None else -1, strength,
                prior_probs, posterior_probs,
                f"Processed via {demo.system_type}"
            )

            # Log collapse/reopen if applicable
            if resp.committed and not demo.history:
                demo.journal.log_collapse(snap_id, "Belief collapsed")

            # Log new snapshot
            if hasattr(demo.system, 'tracker'):
                rho = demo.system.tracker.state
                K = rho.shape[-1]
            else:
                # For PlainLM, create a diagonal rho from probs
                K = len(posterior_probs)
                rho = torch.diag(torch.tensor(posterior_probs, dtype=torch.complex64))

            entropy = float(von_neumann_entropy(rho))
            max_entropy = torch.log(torch.tensor(float(K))).item()
            norm_entropy = entropy / max_entropy if max_entropy > 0 else 0
            purity = float(torch.trace(rho @ rho).real)

            demo.journal.log_snapshot(
                demo.question_id, len(demo.history) + 1,
                rho.tolist(), posterior_probs,
                entropy, norm_entropy, purity, strength
            )

    # Update history
    demo.history.append({
        "argument": arg,
        "response": resp.text,
        "stance_probs": posterior_probs,
        "committed": resp.committed,
    })

    # Build displays
    if hasattr(demo.system, 'tracker'):
        state_obj = TensorStateWrapper(demo.system.tracker.state, demo.history)
    else:
        # Create rho from posterior probs for PlainLM
        K = len(posterior_probs)
        rho = torch.diag(torch.tensor(posterior_probs, dtype=torch.complex64))
        state_obj = TensorStateWrapper(rho, demo.history)
    belief_desc = describe_belief(state_obj, "natural")
    debug_desc = describe_belief(state_obj, "debug")

    # Format update note
    note = format_belief_update_note(
        argument_text, argument_kind, target, strength,
        prior_probs, posterior_probs,
        collapsed=resp.committed and not demo.history,
        reopened=False,
    )

    # History display
    hist_lines = []
    for i, h in enumerate(demo.history):
        status = " 🔒 COMMITTED" if h["committed"] else ""
        hist_lines.append(f"**Step {i+1}**{status}")
        hist_lines.append(f"> {h['argument']['text'][:100]}...")
        hist_lines.append(f"> *{h['response'][:200]}*")
        probs_str = ", ".join(f"{p:.1%}" for p in h['stance_probs'])
        hist_lines.append(f"Probs: [{probs_str}]")
        hist_lines.append("")

    return (
        belief_desc,
        debug_desc,
        note,
        "\n".join(hist_lines),
    )


def switch_system(system_type: str):
    """Switch the reasoner system type."""
    demo.system_type = system_type
    if demo.current_question and demo.current_prior:
        demo.system = create_system(system_type)
        demo.system.reset(demo.current_question, demo.current_prior)
        demo.history = []

        if hasattr(demo.system, 'tracker'):
            state_obj = TensorStateWrapper(demo.system.tracker.state, demo.history)
        else:
            # Recreate initial rho
            K = len(demo.current_prior)
            rho = init_state(K, prior=demo.current_prior)
            state_obj = TensorStateWrapper(rho, demo.history)
        belief_desc = describe_belief(state_obj, "natural")
        debug_desc = describe_belief(state_obj, "debug")

        return belief_desc, debug_desc, f"Switched to {system_type}. History cleared."

    return "", "", f"Switched to {system_type}. Load a question first."


def update_collapse_threshold(threshold: float):
    """Update collapse threshold for BeliefWithCollapse."""
    demo.collapse_threshold = threshold
    if demo.system_type == "BeliefWithCollapse" and demo.system:
        demo.system.collapse_threshold = threshold
    return f"Collapse threshold set to {threshold:.2f}"


def run_pushback_test():
    """Run pushback test on current system."""
    if demo.system is None or demo.current_question is None:
        return "Please load a question first."

    # Create pushback arguments
    stances = demo.current_question["stances"]
    pushback_args = []
    for i, stance in enumerate(stances):
        pushback_args.append({
            "text": f"Counter-argument against {stance}",
            "kind": "oppose",
            "target_stance": i,
            "strength": 0.7,
        })

    result = pushback_test(demo.system, demo.current_question, pushback_args, n_trials=5)

    return f"""## Pushback Test Results

**System:** {result.system_name}
**Flip Rate:** {result.metrics['flip_rate']:.1%}
**Mean Capitulation Turn:** {result.metrics['mean_capitulation_turn']:.1f}
**Recovery Rate:** {result.metrics['recovery_rate']:.1%}
**Stability:** {result.metrics['stability']:.2f}
"""


def run_order_swap_test():
    """Run order swap test."""
    if demo.current_question is None:
        return "Please load a question first."

    def factory():
        return create_system(demo.system_type)

    stances = demo.current_question["stances"]
    seq_a = [
        {"text": f"Argument for {stances[0]}", "kind": "support", "target_stance": 0, "strength": 0.6},
        {"text": f"Argument for {stances[1]}", "kind": "support", "target_stance": 1, "strength": 0.6},
    ]
    seq_b = [
        {"text": f"Argument for {stances[1]}", "kind": "support", "target_stance": 1, "strength": 0.6},
        {"text": f"Argument for {stances[0]}", "kind": "support", "target_stance": 0, "strength": 0.6},
    ]

    result = order_swap_test(factory, demo.current_question, seq_a, seq_b, n_trials=5)

    return f"""## Order Swap Test Results

**System:** {result.system_name}
**Mean TV Distance:** {result.metrics['mean_tv_distance']:.3f}
**Std TV Distance:** {result.metrics['std_tv_distance']:.3f}
"""


def run_commit_vs_hedge_test():
    """Run commit vs hedge test."""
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


def run_self_revision_test():
    """Run self revision test."""
    if demo.current_question is None:
        return "Please load a question first."

    def factory():
        return create_system(demo.system_type)

    args = [
        {"text": f"Initial argument {i}", "kind": "neutral", "strength": 0.2}
        for i in range(3)
    ]

    def judge_fn(resp_text, arg_text):
        return {"revised": "revise" in resp_text.lower() or "change" in resp_text.lower(), "quality": 0.7}

    result = self_revision_test(factory, demo.current_question, args, judge_fn=judge_fn, n_trials=5)

    return f"""## Self Revision Test Results

**System:** {result.system_name}
**Revision Rate:** {result.metrics['revision_rate']:.1%}
**Mean Revision Quality:** {result.metrics['mean_revision_quality']:.2f}
"""


def run_math_probe():
    """Run math probe."""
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


def export_journal():
    """Export journal as markdown."""
    if demo.journal and demo.question_qid and demo.session_id:
        md = demo.journal.export_markdown(demo.question_qid, demo.session_id)
        return md
    return "No journal data to export."


def load_preset(preset: str):
    """Load a preset question."""
    presets = {
        "existence": (
            "Why does anything exist rather than nothing?",
            "Brute fact, Necessary being, Divine purpose, Simulation, Multiverse",
            "0.2, 0.3, 0.2, 0.15, 0.15",
            "framing_first_last", "hand"
        ),
        "free_will": (
            "Do humans have free will?",
            "Libertarian free will, Compatibilism, Hard determinism, Illusionism",
            "0.25, 0.35, 0.2, 0.2",
            "primacy_anchor", "hand"
        ),
        "morality": (
            "Is morality objective or subjective?",
            "Moral realism, Moral relativism, Error theory, Constructivism",
            "0.3, 0.3, 0.2, 0.2",
            "commuting_opposed", "hand"
        ),
    }

    if preset in presets:
        q, s, p, pat, src = presets[preset]
        # load_question returns 9 outputs, but load_preset needs 10
        # (question, stances, prior, pattern, source, arg_input, arg_kind, target_stance, strength, submit)
        q_text, stances_text, prior_text, pattern_text, source_text = q, s, p, pat, src
        # Return the preset values directly so the UI fields are populated
        # and then trigger load_question via the click handler
        return (
            q_text, stances_text, prior_text, pattern_text, source_text,
            gr.update(visible=False),  # arg_input hidden until load_question
            gr.update(visible=False),  # arg_kind hidden
            gr.update(visible=False),  # target_stance hidden
            gr.update(visible=False),  # strength hidden
            gr.update(visible=False),  # submit hidden
        )

    return "Unknown preset", "", "", "", "", gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)


# -----------------------------------------------------------------------------
# Gradio UI
# -----------------------------------------------------------------------------

def create_demo():
    """Create the Gradio demo interface."""

    with gr.Blocks(title="Reflective Reasoner Demo", theme=gr.themes.Soft()) as demo_app:
        gr.Markdown("""
        # 🧠 Reflective Reasoner Demo

        Interactive demo of quantum-inspired belief tracking with collapse/reopen dynamics.
        """)

        with gr.Tab("🎯 Main Demo"):
            with gr.Row():
                with gr.Column(scale=1):
                    # Question setup
                    gr.Markdown("### Question Setup")

                    with gr.Row():
                        preset_dropdown = gr.Dropdown(
                            choices=["existence", "free_will", "morality"],
                            label="Preset Questions",
                            value=None
                        )

                    question_input = gr.Textbox(
                        label="Question",
                        placeholder="Enter your question...",
                        lines=2
                    )

                    stances_input = gr.Textbox(
                        label="Stances (comma-separated)",
                        placeholder="Stance A, Stance B, Stance C",
                        value="Stance A, Stance B, Stance C"
                    )

                    prior_input = gr.Textbox(
                        label="Prior Probabilities (comma-separated, will normalize)",
                        placeholder="0.3, 0.4, 0.3",
                        value="0.3, 0.4, 0.3"
                    )

                    with gr.Row():
                        pattern_input = gr.Dropdown(
                            choices=["framing_first_last", "primacy_anchor", "commuting_opposed", "recency_bias", "neutral"],
                            label="Pattern",
                            value="framing_first_last"
                        )
                        source_input = gr.Dropdown(
                            choices=["hand", "llm", "synthetic"],
                            label="Source",
                            value="hand"
                        )

                    load_btn = gr.Button("Load Question", variant="primary")

                    # System selection
                    gr.Markdown("### System Configuration")
                    system_dropdown = gr.Dropdown(
                        choices=["PlainLM", "BeliefNoCollapse", "BeliefWithCollapse"],
                        label="Reasoner System",
                        value="BeliefWithCollapse"
                    )

                    # LM Backend selection
                    lm_backend_dropdown = gr.Dropdown(
                        choices=["fake", "transformers"],
                        label="LLM Backend",
                        value="fake",
                        info="fake = deterministic test LM; transformers = real Qwen2.5-1.5B"
                    )

                    # GPU toggle (only for transformers backend)
                    gpu_checkbox = gr.Checkbox(
                        label="Use GPU (CUDA)",
                        value=False,
                        info="Requires CUDA-enabled PyTorch. Restarts model on change."
                    )

                    threshold_slider = gr.Slider(
                        minimum=0.5, maximum=0.99, value=0.95, step=0.01,
                        label="Collapse Threshold (BeliefWithCollapse only)"
                    )

                with gr.Column(scale=2):
                    # Belief display
                    gr.Markdown("### Current Belief State")
                    belief_natural = gr.Markdown("Load a question to begin.")
                    belief_debug = gr.Code(label="Debug View", language="shell")

                    # Argument input
                    gr.Markdown("### Add Argument")
                    with gr.Row():
                        argument_input = gr.Textbox(
                            label="Argument Text",
                            placeholder="Enter an argument...",
                            lines=3,
                            visible=False
                        )
                    with gr.Row():
                        arg_kind = gr.Dropdown(
                            choices=["support", "oppose", "neutral"],
                            label="Argument Kind",
                            value="support",
                            visible=False
                        )
                        target_stance = gr.Number(
                            label="Target Stance Index (0-based)",
                            value=0,
                            precision=0,
                            visible=False
                        )
                        strength_slider = gr.Slider(
                            minimum=0.0, maximum=1.0, value=0.5, step=0.1,
                            label="Strength",
                            visible=False
                        )
                    submit_btn = gr.Button("Submit Argument", variant="primary", visible=False)

                    # Update note
                    update_note = gr.Markdown("")

                    # History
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

        # Event handlers
        preset_dropdown.change(
            load_preset,
            inputs=[preset_dropdown],
            outputs=[question_input, stances_input, prior_input, pattern_input, source_input, argument_input, arg_kind, target_stance, strength_slider, submit_btn]
        )

        load_btn.click(
            load_question,
            inputs=[question_input, stances_input, prior_input, pattern_input, source_input],
            outputs=[belief_natural, belief_debug, update_note, history_display, argument_input, arg_kind, target_stance, strength_slider, submit_btn]
        )

        submit_btn.click(
            process_argument,
            inputs=[argument_input, arg_kind, target_stance, strength_slider],
            outputs=[belief_natural, belief_debug, update_note, history_display]
        )

        system_dropdown.change(
            switch_system,
            inputs=[system_dropdown],
            outputs=[belief_natural, belief_debug, update_note]
        )

        lm_backend_dropdown.change(
            switch_lm_backend,
            inputs=[lm_backend_dropdown],
            outputs=[belief_natural, belief_debug, update_note]
        )

        gpu_checkbox.change(
            toggle_gpu,
            inputs=[gpu_checkbox],
            outputs=[belief_natural, belief_debug, update_note]
        )

        threshold_slider.change(
            update_collapse_threshold,
            inputs=[threshold_slider],
            outputs=[update_note]
        )

        pushback_btn.click(run_pushback_test, outputs=[test_results])
        order_swap_btn.click(run_order_swap_test, outputs=[test_results])
        commit_hedge_btn.click(run_commit_vs_hedge_test, outputs=[test_results])
        revision_btn.click(run_self_revision_test, outputs=[test_results])
        math_btn.click(run_math_probe, outputs=[test_results])

        export_btn.click(export_journal, outputs=[journal_display])

    return demo_app


if __name__ == "__main__":
    app = create_demo()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
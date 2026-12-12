# Reflective Reasoner

A quantum-inspired belief state model for reflective reasoning with order effects.

## Overview

The Reflective Reasoner models belief states as density matrices (quantum-inspired) and updates them through measurement operators when processing arguments. This captures order effects, superposition, and contextuality in reasoning.

## Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Train a Model

```bash
# Train with default settings (50 epochs, CPU)
python -m belief.train --data data/batch1.jsonl --out runs/my_run

# Train with GPU and more epochs
python -m belief.train --data data/batch1.jsonl --device cuda --epochs 150 --out runs/my_run

# Train with custom encoder settings
python -m belief.train --data data/batch1.jsonl --mode soft_projector --strength-init 0.5 --init-coherence 1.0 --epochs 150

# Train with order pair training
python -m belief.train --data data/batch1.jsonl --epochs 150 --pair-every 1

# Enable Weights & Biases logging
python -m belief.train --data data/batch1.jsonl --wandb --wandb-project reflective-reasoner
```

### Run Generalization Experiment

```bash
# Leave-one-out cross-validation (recommended)
python scripts/run_experiment.py --data data/batch1.jsonl --cv loo --epochs 150 --lr 3e-3 --out results

# Split cross-validation with multiple seeds
python scripts/run_experiment.py --data data/batch1.jsonl --cv split --seeds 5 --epochs 150 --lr 3e-3 --out results
```

### Run Tests

```bash
# Run all tests
python -m pytest tests/

# Run tests excluding slow tests
python -m pytest tests/ -m "not slow"

# Run with coverage
python -m pytest tests/ --cov=belief --cov-report=html
```

## Command Reference

### `python -m belief.train`

| Argument | Default | Description |
|----------|---------|-------------|
| `--data` | (required) | Path to JSONL data file |
| `--out` | `runs/default` | Output directory for checkpoints and logs |
| `--epochs` | `50` | Number of training epochs |
| `--batch-size` | `16` | Batch size |
| `--lr` | `3e-4` | Learning rate |
| `--seed` | `42` | Random seed |
| `--device` | `cuda` if available else `cpu` | Device to use |
| `--mode` | `soft_projector` | Encoder mode: `soft_projector` or `full_psd` |
| `--strength-init` | `0.05` | Initial strength for encoder |
| `--init-coherence` | `0.0` | Initial coherence for belief state (0=diagonal, 1=pure) |
| `--patience` | `10` | Early stopping patience (0=off) |
| `--pair-every` | `5` | Train on order pairs every N steps |
| `--wandb` | `False` | Enable Weights & Biases logging |
| `--wandb-project` | `reflective-reasoner` | W&B project name |
| `--wandb-entity` | `None` | W&B entity (team) |
| `--log-every` | `10` | Print epoch summary every N epochs |
| `--verbose` | `False` | Print per-step training logs |
| `--val-on-train` | `False` | Evaluate on training questions (for overfit checks) |
| `--no-baseline` | `False` | Skip baseline comparison |

### `python scripts/run_experiment.py`

| Argument | Default | Description |
|----------|---------|-------------|
| `--data` | (required) | Path to JSONL data file |
| `--out` | `results` | Output directory for results |
| `--epochs` | `150` | Training epochs per fold |
| `--lr` | `3e-3` | Learning rate |
| `--cv` | `loo` | Cross-validation method: `loo` or `split` |
| `--seeds` | `3` | Number of seeds for split CV |
| `--val-ratio` | `0.2` | Validation ratio for split CV |
| `--batch-size` | `16` | Batch size |
| `--device` | `cpu` | Device to use |
| `--patience` | `0` | Early stopping patience (0=off) |
| `--log-every` | `10` | Print epoch summary every N epochs |
| `--verbose` | `False` | Print per-step logs |
| `--no-early-stop` | `True` | Disable early stopping (default ON for fair comparison) |

## Data Format

The data file is a JSONL file with one question per line:

```json
{
  "qid": "q1",
  "question": "Is AI beneficial?",
  "prior": [0.33, 0.33, 0.34],
  "stances": ["Yes", "No", "Uncertain"],
  "sequences": [
    {
      "arguments": [
        {"text": "AI improves healthcare", "strength": 0.8, "stance": 0, "neutral": false},
        {"text": "AI may cause job loss", "strength": 0.7, "stance": 1, "neutral": false}
      ],
      "final_target": [0.6, 0.2, 0.2],
      "pair_id": "pair1",
      "order": "A_then_B"
    }
  ]
}
```

## Data Caveat: Weak Supervision

**Important**: The target distributions (`final_target`, `target_probs`) and order-effect labels (`should_differ`, `min_tv_gap`) in `data/all.jsonl` are **weak supervision signals**, not ground truth.

| Source | Target Quality | Order Labels |
|--------|----------------|--------------|
| `hand` | Expert intuition / author judgment | Author judgment based on pattern |
| `llm`  | LLM simulation (may be inconsistent) | LLM judgment based on pattern |
| `human` | Aggregated human ratings (multiple raters) | Derived from rated TV gap with minimum-N threshold |

Only rows with `source: "human"` have targets and order labels derived from actual human judgments. All other rows use synthetic targets that may not reflect true human reasoning patterns.

**Implications for evaluation**:
- Models trained on `hand`/`llm` data may learn to mimic the synthetic target generator rather than true human reasoning
- Generalization results on `hand`/`llm` test splits should be interpreted cautiously
- For honest evaluation, reserve `human`-sourced rows for final testing only
- The `scripts/final_eval.py` and `scripts/create_splits.py` tools support separating by source

## Project Structure

```
reflective-reasoner/
├── belief/
│   ├── __init__.py
│   ├── encoder.py      # ArgumentEncoder, CommutativeEncoder
│   ├── losses.py       # Loss functions, TrainConfig
│   ├── state.py        # Density matrix operations, BeliefState
│   ├── train.py        # Dataset, training loop, evaluation
│   └── _tensor_utils.py # Unified tensor utilities
├── scripts/
│   └── run_experiment.py  # Generalization experiment
├── tests/
│   ├── test_encoder.py
│   ├── test_state.py
│   ├── test_train.py
│   ├── test_losses.py
│   └── test_collapse.py
├── data/
│   └── batch1.jsonl    # Example data
├── requirements.txt
├── pytest.ini
└── README.md
```

## Key Concepts

### Density Matrices
Belief states are represented as complex Hermitian positive semidefinite matrices ρ with trace 1:
- Diagonal elements: stance probabilities
- Off-diagonal elements: quantum coherence (superposition)

### Measurement Operators
Arguments are encoded as measurement operators M:
- `soft_projector`: M = I + (s·e^{iφ} - 1)|k⟩⟨k| (non-commuting, captures order effects)
- `full_psd`: M = V·diag(λ)·V† (learned PSD matrix)
- `commutative`: Diagonal M (classical, no order effects)

### Loss Functions
- **Step Loss**: KL divergence at each reasoning step
- **Final Loss**: KL divergence on final prediction
- **Neutral Loss**: Penalizes belief change on neutral arguments
- **Order Loss**: Encourages different outcomes for different argument orders
- **Strength Reg**: L1 regularization on strength parameters
- **Validity Loss**: Monitors trace and PSD constraints

## Variants Compared in Experiment

| Variant | Mode | Strength Init | Init Coherence | Purpose |
|---------|------|---------------|----------------|---------|
| `quantum` | soft_projector | 0.5 | 1.0 | Full quantum model |
| `commutative` | commutative | 0.05 | 0.0 | Classical baseline |
| `ablation_low_strength` | soft_projector | 0.05 | 0.0 | Low strength ablation |
| `ablation_no_coherence` | soft_projector | 0.5 | 0.0 | No coherence ablation |

## Output Files

After running the experiment, the following files are generated in the output directory:
- `experiment.json` - Raw results and summary statistics
- `experiment.md` - Auto-generated Markdown report with tables
- `experiment.png` - Combined bar charts (KL + Order Gap)
- `experiment_kl.png` - Final KL divergence bar chart
- `experiment_order_gap.png` - Order gap bar chart

## Train/Inference Parity

Train/inference parity means the belief state updates during training and inference use the **exact same code path**. This is guaranteed by:

1. **Unified Input Builder** (`belief/inputs.py`): The `build_belief_inputs()` function constructs encoder inputs identically for training and inference. It handles text embedding, stance encoding, and argument ordering consistently.

2. **Checkpoint Serialization** (`belief/checkpoint.py`): Checkpoints save the full `encoder_config` (embed_dim, K_max, hidden, mode, complex_dtype, dropout, strength_init, use_attention, num_attention_heads) plus `TrainConfig` as a dict. `load_encoder()` reconstructs the exact encoder architecture and config.

3. **RNG Isolation in Encoder**: The `ArgumentEncoder` uses a dedicated `torch.Generator` for its internal random operations (e.g., complex phase sampling in `full_psd` mode), seeded from the global seed. This prevents training-time RNG state from leaking into inference or vice versa.

4. **Same Dataset Logic**: `BeliefDataset` uses the same `build_belief_inputs()` for both training and evaluation. The `pair_mode` flag only changes output format (single sequence vs. order pair), not the core belief update logic.

5. **Demo Integration Warning**: The Gradio demo (`demo/app.py`) checks `is_trained_checkpoint()` and displays a visible warning if `epoch=-1` (random weights), ensuring no silent evaluation with untrained models.

**To verify parity**: Run `python -m belief.train --data data/all.jsonl --epochs 1 --val-on-train` and compare the training loss with a manual inference loop using the same checkpoint and data.

---

## Training with Fixed Splits (`--splits`)

The `--splits` argument protects the test split from data leakage by enforcing fixed train/val/test partitions.

### Create Splits Once
```bash
# Create stratified splits (default: 70/15/15 train/val/test)
python scripts/create_splits.py --data data/all.jsonl --out data/splits.json --seed 42
```

### Train with Fixed Splits
```bash
# Training uses ONLY train split; validation uses ONLY val split
python -m belief.train --data data/all.jsonl --splits data/splits.json --epochs 150 --strength-init 0.5 --init-coherence 1.0
```

### Key Behaviors
- **Without `--splits`**: Random split by seed (WARNING printed; test split NOT protected)
- **With `--splits`**: Fixed splits from `splits.json`; test questions never seen during training
- **Checkpoint metadata**: `train_qids` and `val_qids` saved in checkpoint for leakage auditing
- **Final evaluation**: `scripts/final_eval.py` validates test split is disjoint from checkpoint train/val qids

### Run Experiment with Fixed Splits
```bash
python scripts/run_experiment.py --data data/all.jsonl --splits data/splits.json --cv split --seeds 5
```
This runs cross-validation on train+val only, keeping the test split completely held out.

---

## Dataset Suite: Creating and Validating Data

### Generate Synthetic Data Prompt
```bash
# Print LLM prompt for generating new questions
python -m scripts.make_synthetic_data prompt --num-questions 20 > prompt.txt
```

### Validate JSONL File
```bash
# Validate structure, probabilities, indices, pattern consistency
python -m scripts.make_synthetic_data validate data/all.jsonl --verbose
```

### Ingest LLM-Generated Batches
```bash
# Parse raw LLM output (with markdown fences), validate, deduplicate, append
python scripts/ingest_batch.py data/raw/batch2_raw.txt --batch-name batch2
```

### Human Rating Pipeline
```bash
# 1. Create rating form CSV (A/B orderings randomized per subject)
python scripts/make_rating_form.py --data data/all.jsonl --out data/rating_form.csv --subjects 20

# 2. After collecting Google Form responses (exported as CSV):
python scripts/ingest_ratings.py --ratings data/ratings.csv --data data/all.jsonl --out data/all.jsonl --min-n 3 --tv-threshold 0.15 --force
```

---

## Expressed vs Internal Stance

The system maintains **two distinct probability distributions** per update:

| Distribution | Source | Purpose |
|--------------|--------|---------|
| **Expressed stance** (`stance_probs`) | LM classifier output (`classify_stance`) | What the model *says* / verbalizes |
| **Internal belief** (`belief_probs`) | Diagonal of density matrix `rho` | Quantum belief state (includes coherence) |

### Why They Differ
- **BeliefWithCollapse / BeliefNoCollapse**: `stance_probs` comes from the LM reading the updated belief state; `belief_probs` is the raw diagonal of `rho`. They can diverge due to:
  - Collapse/reopen dynamics (internal state collapses but LM may express uncertainty)
  - LM classification noise (FakeLM is deterministic; real LMs have variance)
- **PlainLM**: No quantum state; both are identical (`belief_probs = stance_probs`)
- **BeliefCommutative**: Classical diagonal-only state; `stance_probs ≈ belief_probs`

### In the Harness
`Response` dataclass (eval/harness.py) carries both:
```python
stance_probs: list[float]   # Expressed (what LM says)
belief_probs: list[float]   # Internal (rho diagonal)
```

The evaluation tests (order_swap, pushback, etc.) compare **expressed** `stance_probs` across sequences to measure order effects. Internal `belief_probs` is available for analysis but not used for the primary order-gap metric.

---

## Conflict-Threshold Range

The `CollapseRule` with `trigger="conflict"` uses the `conflict(rho)` metric (from `belief/state.py`), which measures internal tension in the density matrix.

### Valid Range
For a K-stance system, the maximum possible conflict is **1 - 1/K**:
- K=3: max = 0.667
- K=4: max = 0.75
- K=5: max = 0.80

### Practical Guidelines
| Threshold | Behavior |
|-----------|----------|
| < 0.3 | Very sensitive; collapses frequently, may over-commit |
| 0.4 - 0.6 | Balanced; recommended for K=3 (default 0.45 in demo) |
| > 1 - 1/K | **Impossible to trigger**; warning emitted once per rule instance |

The demo (`demo/app.py`) defaults to `conflict_threshold = 0.45` (valid for K=3, max=0.667). The `demo/app.py` clamps the threshold slider to `[0.0, max_conflict * 0.99]` to prevent impossible settings.

**Recommendation**: Use `trigger="conflict"` with `threshold=0.45` for K=3. Avoid `entropy` or `shannon` triggers for pure states (they never fire on collapsed states).

---

## Claims Policy

This project is a **research prototype** exploring quantum-inspired belief modeling for order effects in reasoning. The following claims are **supported by the current implementation and experiments**:

### Supported Claims ✅
- The quantum-inspired density matrix model captures order effects that classical baselines miss
- `soft_projector` mode produces non-commuting measurement operators; `commutative` mode does not
- With `--strength-init 0.5 --init-coherence 1.0`, the quantum variant achieves lower KL and higher order gap than the commutative baseline on the 5 training questions (reproducible with fixed seed)
- The collapse rule provides a mechanism for spontaneous belief commitment and re-opening based on internal tension
- The evaluation harness compares systems on identical prompts, history, and stance classification with bootstrap CIs over questions

### Not Supported / Out of Scope ❌
- **No consciousness claims**: The density matrix is a mathematical representation, not a claim about phenomenal consciousness
- **No AGI / general intelligence**: The system operates on a fixed set of pre-defined stances and arguments
- **No cognitive science validation**: Human rating pipeline (`scripts/ingest_ratings.py`) is tooling only; no IRB-approved studies conducted
- **No causal interpretation**: Order effects are correlational (trained on synthetic targets); causal claims require controlled human experiments
- **No quantum physics claims**: "Quantum-inspired" refers to the mathematical formalism (density matrices, non-commuting operators), not physical quantum processes

### Honest Evaluation Requirements
- Test split MUST be protected via `--splits` (Phase 6)
- Final evaluation runs ONCE via `scripts/final_eval.py` with leakage check
- All comparisons use `fair_comparison=True` (no early stopping, no best-epoch selection)
- Bootstrap CIs are computed over questions, not runs

---

## License

MIT
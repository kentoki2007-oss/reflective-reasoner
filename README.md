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

## License

MIT
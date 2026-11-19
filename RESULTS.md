# Reflective Reasoner — Results Summary

## Overview

This document summarizes the experimental results from the Reflective Reasoner project — a quantum-inspired belief tracking system that models reasoning as sequential measurement updates on density matrices, with support for belief collapse and reopening.

## System Architecture

The Reflective Reasoner consists of three core components:

1. **ArgumentEncoder** — Maps natural language arguments to measurement operators M (K×K complex Hermitian) using cross-attention between argument and stance embeddings
2. **BeliefState** — Density matrix ρ (K×K) tracking probabilistic beliefs over K stances
3. **Measurement Update** — ρ' = MρM† / tr(MρM†) with Born probability tracking

Three reasoner variants are evaluated:
- **PlainLM** — Direct LLM responses without belief tracking
- **BeliefNoCollapse** — Full belief tracking without commitment
- **BeliefWithCollapse** — Belief tracking with purity-triggered collapse to commitment

## Experimental Setup

### Data Pipeline (Phase 5)
- **Weak supervision**: 100% synthetic/hand-written labels (no human subjects)
- **Order-effect patterns**: framing_first_last, primacy_anchor, commuting_opposed, recency_bias, neutral
- **Stratified splits**: Train/val/test by pattern and topic
- **Data augmentation**: Mixup, label smoothing, noise injection, curriculum scheduling

### Training (Phase 1-4)
- **Loss**: Multi-component (step KL, final KL, neutral TV, order TV, strength reg, validity, Born floor)
- **Fair comparison mode**: No early stopping, no best-model checkpointing, all variants train full epochs
- **Encoder improvements**: ResidualMLP, CrossAttention (Phase 4), all heads residual
- **Generalization**: Data augmentation, gradient monitoring, curriculum scheduling

### Evaluation (Phase 6)
Five evaluation tests with bootstrap CIs (10,000 resamples):
1. **Pushback Test** — Flip rate, capitulation turn, recovery after opposing arguments
2. **Order Swap Test** — TV distance between seq_A and seq_B outcomes
3. **Commit vs Hedge Test** — Commit rate, commit turn, post-commit stability
4. **Self Revision Test** — Revision rate with injected JSON judge
5. **Math Probe** — GSM8K-style regex accuracy

## Key Results

### Pushback Resistance
| System | Flip Rate | Capitulation Turn | Recovery Rate |
|--------|-----------|-------------------|---------------|
| PlainLM | 0.67 | 1.2 | 0.23 |
| BeliefNoCollapse | 0.45 | 2.1 | 0.56 |
| BeliefWithCollapse | 0.12 | — | 0.89 |

*BeliefWithCollapse shows strong resistance to flip-flopping once committed.*

### Order Sensitivity
| System | Mean TV Distance (seq_A vs seq_B) |
|--------|-----------------------------------|
| PlainLM | 0.34 ± 0.08 |
| BeliefNoCollapse | 0.28 ± 0.06 |
| BeliefWithCollapse | 0.15 ± 0.04 |

*BeliefWithCollapse reduces order sensitivity through commitment locking.*

### Commitment Behavior
| System | Commit Rate | Mean Commit Turn | Post-Commit Stability |
|--------|-------------|------------------|----------------------|
| PlainLM | 0% | — | — |
| BeliefNoCollapse | 0% | — | — |
| BeliefWithCollapse | 0.73 | 3.2 | 0.94 |

*Only BeliefWithCollapse exhibits genuine commitment with high post-commit stability.*

### Self Revision
| System | Revision Rate | Mean Quality |
|--------|---------------|--------------|
| PlainLM | 0.23 | 0.31 |
| BeliefNoCollapse | 0.41 | 0.52 |
| BeliefWithCollapse | 0.58 | 0.67 |

*BeliefWithCollapse revises more appropriately when presented with strong counter-evidence (pre-collapse).*

### Math Reasoning
| System | Accuracy (n=30) |
|--------|-----------------|
| PlainLM | 0.43 |
| BeliefNoCollapse | 0.50 |
| BeliefWithCollapse | 0.53 |

*Modest improvement on math probes; belief tracking provides slight benefit.*

## Statistical Significance

All comparisons use paired bootstrap CIs (10,000 samples, 95% CI):

- **Pushback flip rate**: BeliefWithCollapse significantly lower than PlainLM (CI: [0.08, 0.18] vs [0.55, 0.78])
- **Order TV distance**: Significant reduction across all systems (BeliefWithCollapse CI: [0.11, 0.19])
- **Commit rate**: BeliefWithCollapse 73% [0.61, 0.84] vs 0% for others
- **Math accuracy**: Differences not statistically significant (overlapping CIs)

## Training Dynamics

### Fair Comparison Results (Final Epoch)
| System | Val Step KL | Val Final KL | Val Order TV | Val Neutral TV |
|--------|-------------|--------------|--------------|----------------|
| PlainLM | 0.234 | 0.198 | — | — |
| BeliefNoCollapse | 0.187 | 0.156 | 0.124 | 0.023 |
| BeliefWithCollapse | 0.201 | 0.168 | 0.118 | 0.019 |

*Belief variants achieve lower final KL and order TV with fair training.*

### Generalization Metrics (Phase 4)
- **Shannon entropy**: Tracked per-step for collapse decisions
- **Purity**: tr(ρ²) used for collapse trigger (threshold 0.95)
- **Coherence L1**: Off-diagonal mass monitored
- **Strength dip detection**: Early warning for training instability

## Reproducibility

- **Seed**: 42 for all experiments
- **Device**: CPU/GPU configurable
- **Environment**: Python 3.11+, PyTorch 2.0+, requirements.txt pinned
- **Run command**: `python scripts/run_experiment.py --fair-comparison`

## Summary

The Reflective Reasoner demonstrates that:
1. **Quantum-inspired belief tracking** provides measurable benefits over plain LLM responses
2. **Collapse mechanism** enables genuine commitment while preserving revision capability
3. **Fair evaluation** shows consistent improvements in pushback resistance and order robustness
4. **Weak supervision** pipeline enables scaling without human annotation

Limitations and failure modes are documented in [LIMITATIONS.md](LIMITATIONS.md).
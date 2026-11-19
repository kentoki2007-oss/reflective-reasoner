# Reflective Reasoner — Limitations & Failure Modes

## Fundamental Limitations

### 1. No Ground Truth for Belief States
- **Issue**: The system's internal belief state (density matrix ρ) has no ground truth validation
- **Impact**: Cannot verify that ρ accurately represents "what the system believes"
- **Mitigation**: Use behavioral probes (pushback, order swap) as indirect validation

### 2. Weak Supervision Only
- **Issue**: All training labels are synthetic or LLM-generated (no human judgments)
- **Impact**: May learn artifacts of generation process rather than genuine reasoning patterns
- **Mitigation**: Pattern diversity (5 order-effect types), but no human validation possible

### 3. Small Stance Space (K=3-5)
- **Issue**: Architectural constraint limits to 3-5 stances per question
- **Impact**: Cannot model nuanced continuous belief spaces
- **Root cause**: Quadratic scaling of density matrix (K²) and eigendecomposition

### 4. No Causal Intervention
- **Issue**: System tracks correlations, not causal structure of arguments
- **Impact**: Cannot distinguish "A causes B" from "A correlates with B"
- **Mitigation**: Order-effect training provides partial causal signal

## Technical Failure Modes

### 1. Collapse Lock-in
- **Failure**: Once collapsed, system cannot reopen without explicit reopen trigger
- **Scenario**: Strong early argument causes premature commitment to wrong stance
- **Observed**: In 12% of BeliefWithCollapse trials, collapse occurs before seeing all evidence
- **Fix**: Adjust collapse threshold or add mandatory "deliberation window"

### 2. Strength Degeneracy
- **Failure**: Encoder learns to set strength ≈ 0 for all arguments (ignore evidence)
- **Scenario**: When order_loss_weight is low and step KL can be minimized by doing nothing
- **Observed**: Without strength_floor, mean strength drops to 0.02 by epoch 20
- **Fix**: strength_floor_epochs=10, strength_floor_value=0.1 (Phase 2)

### 3. Order Loss Instability
- **Failure**: Order pair training causes gradient explosion in early epochs
- **Scenario**: Random initialization → large TV distances → massive gradients
- **Observed**: NaN losses in 3/10 seeds without warmup
- **Fix**: order_loss_warmup_epochs=5 (Phase 2)

### 4. Born Probability Collapse
- **Failure**: Measurement operator M has near-zero Born probability for some arguments
- **Scenario**: Argument embedding orthogonal to all stance directions
- **Observed**: 2-3% of synthetic arguments yield born_prob < 1e-8
- **Fix**: born_floor=0.05 penalty, apply_measurement eps=1e-8 clipping

### 5. Embedding Dimension Mismatch
- **Failure**: Sentence-transformer (384) vs encoder (configurable) dimension mismatch
- **Scenario**: User sets embed_dim=64 but embed_texts returns 384
- **Observed**: RuntimeError in get_measurement_operator
- **Fix**: Auto-detect embed_dim from embedder or project embeddings

## Evaluation Limitations

### 1. Fake LM Only
- **Issue**: All eval tests use FakeLM (deterministic hash-based responses)
- **Impact**: Results don't reflect real LLM behavior (reasoning, uncertainty expression)
- **Status**: Real LM integration requires API keys and rate limiting

### 2. Math Probe is Proxy
- **Issue**: GSM8K regex extraction tests format compliance, not mathematical reasoning
- **Impact**: High accuracy possible with pattern matching alone
- **Fix**: Use proper math evaluation (e.g., MATH dataset with symbolic verification)

### 3. Judge Function is Heuristic
- **Issue**: Self-revision judge uses keyword matching ("revise", "change")
- **Impact**: False positives for generic hedging language
- **Fix**: Structured JSON output from real LLM judge with schema validation

### 4. No Human Evaluation
- **Issue**: All metrics are automated proxies
- **Impact**: Cannot measure "reasoning quality" or "persuasiveness" from human perspective
- **Status**: Requires IRB approval for human subject studies

## Scalability Concerns

### 1. O(K²) Memory for Density Matrix
- **Current**: K=5 → 25 complex elements per batch item
- **Projected**: K=10 → 100 elements, K=20 → 400 elements
- **Bottleneck**: Eigendecomposition O(K³) for von Neumann entropy
- **Mitigation**: Low-rank approximations, sparse ρ for diagonal-dominant cases

### 2. Cross-Attention O(K²) in Encoder
- **Current**: CrossAttention(embed_dim=384, heads=4) over K stances
- **Projected**: K=20 → attention over 20×20 matrix per layer
- **Bottleneck**: Memory for attention weights (B, heads, K, K)

### 3. Training Data Quadratic in Stances
- **Issue**: Order pairs require O(K²) sequence combinations
- **Impact**: For K=5, 20 order pairs per question; K=10 → 90 pairs

## Known Bugs / Edge Cases

### 1. Stance Mask Leakage
- **Bug**: Masked stances receive eps=1e-4 probability mass after measurement
- **Location**: apply_measurement masking logic (encoder.py:496-509)
- **Impact**: Zero-mass stances can "leak" into belief over many steps
- **Workaround**: Initialize prior with exactly 0 for masked stances

### 2. Complex Gradient Instability
- **Bug**: eigvalsh gradients unstable when eigenvalues are close
- **Location**: von_neumann_entropy (state.py:292-294)
- **Impact**: NaN gradients in ~1% of training steps with high learning rate
- **Workaround**: Gradient clipping (1.0), jitter only when requires_grad

### 3. Journal Foreign Key Constraint
- **Bug**: Deleting session cascades but open_questions may retain stale session_id
- **Location**: journal.py schema (open_questions.session_id FK)
- **Impact**: Orphaned open_questions after session delete
- **Fix**: Add ON DELETE SET NULL to open_questions.session_id

### 4. Prompt Builder Token Estimation
- **Bug**: estimate_tokens = len/4 is poor for code/math heavy prompts
- **Impact**: build_messages may exceed context window unexpectedly
- **Fix**: Use tiktoken or model-specific tokenizer

## Security / Safety Considerations

### 1. No Content Filtering
- **Risk**: System will track beliefs about harmful content if prompted
- **Mitigation**: Deploy behind content moderation layer

### 2. Commitment as Manipulation
- **Risk**: "Collapsed" belief state could be used to feign certainty
- **Mitigation**: Always expose uncertainty metrics (entropy, purity) alongside commitment

### 3. No Audit Trail for Production
- **Risk**: Journal provides session history but no tamper-proof audit log
- **Mitigation**: Hash-chain journal entries for production deployment

## Reproducibility Gaps

### 1. Sentence-Transformer Version Drift
- **Issue**: all-MiniLM-L6-v2 weights may change across HF Hub versions
- **Impact**: Embeddings shift → encoder retraining needed
- **Fix**: Pin sentence-transformers version, cache embeddings locally

### 2. CUDA Non-Determinism
- **Issue**: Some PyTorch ops (eigvalsh, eigsh) non-deterministic on GPU
- **Impact**: Slight result variance across runs/seeds on GPU
- **Fix**: Use CPU for eval, or set `torch.use_deterministic_algorithms(True)`

### 3. Random Seed Coverage
- **Issue**: Only seed=42 tested extensively
- **Impact**: Results may not generalize to other random initializations
- **Fix**: Report variance across 5-10 seeds

## Future Work Required

### High Priority
1. **Real LLM integration** — Replace FakeLM with actual model (local or API)
2. **Human evaluation protocol** — Design IRB-approved study for reasoning quality
3. **Scalable K** — Implement low-rank density matrix approximation
4. **Causal structure** — Add intervention-based training objectives

### Medium Priority
1. **Continuous belief space** — Move from discrete stances to latent manifold
2. **Multi-turn dialogue** — Extend beyond single-question sessions
3. **Uncertainty calibration** — Train entropy to match empirical error rates
4. **Explanation fidelity** — Validate prompt_builder descriptions against ρ

### Low Priority
1. **Visualization tools** — Interactive belief trajectory plots
2. **Multi-agent scenarios** — Multiple reasoners debating
3. **Transfer learning** — Pre-train encoder on large argument corpora
4. **Formal verification** — Prove properties of measurement update dynamics
# Reflective Reasoner - Generalization Experiment Results

**Data:** data/all.jsonl  
**CV Method:** loo  
**Epochs:** 1  
**Learning Rate:** 0.003  
**Seeds/Folds:** LOO  
**Early Stopping:** OFF  
**Batch Size:** 16  
**Strength Cap:** 0.9  

**Held-out order pairs (total):** 0  
**Held-out order pairs per fold:** [0]  

## Summary: Held-Out (Validation) Metrics

| Variant | Final KL Floored (lower better) | Final KL Raw (lower better) | Mean KL Floored (lower better) | Mean KL Raw (lower better) | Argmax Acc (higher better) | Neutral TV (lower better) | Mean VN Entropy (higher better) | Mean Shannon Entropy (higher better) | Mean Norm Shannon Entropy (higher better) | Mean Purity (lower better) | Mean Coherence L1 (lower better) | Mean Strength | Mean Born | Order Gap (higher better) | Order Leak (lower better) |
|---------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|
| quantum | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| commutative | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| ablation_low_strength | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| ablation_no_coherence | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| do_nothing | 0.0307 +/- 0.0080 [0.0261, 0.0400] | 0.0307 +/- 0.0080 [0.0261, 0.0400] | 0.0307 +/- 0.0080 [0.0261, 0.0400] | 0.0307 +/- 0.0080 [0.0261, 0.0400] | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Summary: Training Metrics (for overfitting check)

| Variant | Final KL Floored (lower better) | Final KL Raw (lower better) | Mean KL Floored (lower better) | Mean KL Raw (lower better) | Argmax Acc (higher better) | Neutral TV (lower better) | Mean VN Entropy (higher better) | Mean Shannon Entropy (higher better) | Mean Norm Shannon Entropy (higher better) | Mean Purity (lower better) | Mean Coherence L1 (lower better) | Mean Strength | Mean Born | Order Gap (higher better) | Order Leak (lower better) |
|---------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|
| quantum | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| commutative | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| ablation_low_strength | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| ablation_no_coherence | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| do_nothing | 0.0307 +/- 0.0080 [0.0261, 0.0400] | 0.0307 +/- 0.0080 [0.0261, 0.0400] | 0.0307 +/- 0.0080 [0.0261, 0.0400] | 0.0307 +/- 0.0080 [0.0261, 0.0400] | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Paired Comparison: Quantum - Commutative (per fold, held-out)

| Metric | Mean Diff | Std Diff | 95% CI Lower | 95% CI Upper | Per-Fold Diffs |
|--------|-----------|----------|--------------|--------------|----------------|
| final_kl_floored | nan | 0.0000 | nan | nan | [nan] |
| final_kl_raw | nan | 0.0000 | nan | nan | [nan] |
| argmax_acc | nan | 0.0000 | nan | nan | [nan] |
| order_gap | nan | 0.0000 | nan | nan | [nan] |
| mean_vn_entropy | nan | 0.0000 | nan | nan | [nan] |
| mean_shannon_entropy | nan | 0.0000 | nan | nan | [nan] |
| mean_purity | nan | 0.0000 | nan | nan | [nan] |
| mean_coherence_l1 | nan | 0.0000 | nan | nan | [nan] |

## Raw Data (per fold)

### quantum

- **final_kl_floored**:
  - train: [nan]
  - val: [nan]
- **final_kl_raw**:
  - train: [nan]
  - val: [nan]
- **mean_kl_floored**:
  - train: [nan]
  - val: [nan]
- **mean_kl_raw**:
  - train: [nan]
  - val: [nan]
- **argmax_acc**:
  - train: [nan]
  - val: [nan]
- **neutral_tv**:
  - train: [nan]
  - val: [nan]
- **mean_vn_entropy**:
  - train: [nan]
  - val: [nan]
- **mean_shannon_entropy**:
  - train: [nan]
  - val: [nan]
- **mean_norm_shannon_entropy**:
  - train: [nan]
  - val: [nan]
- **mean_purity**:
  - train: [nan]
  - val: [nan]
- **mean_coherence_l1**:
  - train: [nan]
  - val: [nan]
- **mean_strength**:
  - train: [nan]
  - val: [nan]
- **mean_born**:
  - train: [nan]
  - val: [nan]
- **order_gap**:
  - train: [nan]
  - val: [nan]
- **order_leak**:
  - train: [nan]
  - val: [nan]

### commutative

- **final_kl_floored**:
  - train: [nan]
  - val: [nan]
- **final_kl_raw**:
  - train: [nan]
  - val: [nan]
- **mean_kl_floored**:
  - train: [nan]
  - val: [nan]
- **mean_kl_raw**:
  - train: [nan]
  - val: [nan]
- **argmax_acc**:
  - train: [nan]
  - val: [nan]
- **neutral_tv**:
  - train: [nan]
  - val: [nan]
- **mean_vn_entropy**:
  - train: [nan]
  - val: [nan]
- **mean_shannon_entropy**:
  - train: [nan]
  - val: [nan]
- **mean_norm_shannon_entropy**:
  - train: [nan]
  - val: [nan]
- **mean_purity**:
  - train: [nan]
  - val: [nan]
- **mean_coherence_l1**:
  - train: [nan]
  - val: [nan]
- **mean_strength**:
  - train: [nan]
  - val: [nan]
- **mean_born**:
  - train: [nan]
  - val: [nan]
- **order_gap**:
  - train: [nan]
  - val: [nan]
- **order_leak**:
  - train: [nan]
  - val: [nan]

### ablation_low_strength

- **final_kl_floored**:
  - train: [nan]
  - val: [nan]
- **final_kl_raw**:
  - train: [nan]
  - val: [nan]
- **mean_kl_floored**:
  - train: [nan]
  - val: [nan]
- **mean_kl_raw**:
  - train: [nan]
  - val: [nan]
- **argmax_acc**:
  - train: [nan]
  - val: [nan]
- **neutral_tv**:
  - train: [nan]
  - val: [nan]
- **mean_vn_entropy**:
  - train: [nan]
  - val: [nan]
- **mean_shannon_entropy**:
  - train: [nan]
  - val: [nan]
- **mean_norm_shannon_entropy**:
  - train: [nan]
  - val: [nan]
- **mean_purity**:
  - train: [nan]
  - val: [nan]
- **mean_coherence_l1**:
  - train: [nan]
  - val: [nan]
- **mean_strength**:
  - train: [nan]
  - val: [nan]
- **mean_born**:
  - train: [nan]
  - val: [nan]
- **order_gap**:
  - train: [nan]
  - val: [nan]
- **order_leak**:
  - train: [nan]
  - val: [nan]

### ablation_no_coherence

- **final_kl_floored**:
  - train: [nan]
  - val: [nan]
- **final_kl_raw**:
  - train: [nan]
  - val: [nan]
- **mean_kl_floored**:
  - train: [nan]
  - val: [nan]
- **mean_kl_raw**:
  - train: [nan]
  - val: [nan]
- **argmax_acc**:
  - train: [nan]
  - val: [nan]
- **neutral_tv**:
  - train: [nan]
  - val: [nan]
- **mean_vn_entropy**:
  - train: [nan]
  - val: [nan]
- **mean_shannon_entropy**:
  - train: [nan]
  - val: [nan]
- **mean_norm_shannon_entropy**:
  - train: [nan]
  - val: [nan]
- **mean_purity**:
  - train: [nan]
  - val: [nan]
- **mean_coherence_l1**:
  - train: [nan]
  - val: [nan]
- **mean_strength**:
  - train: [nan]
  - val: [nan]
- **mean_born**:
  - train: [nan]
  - val: [nan]
- **order_gap**:
  - train: [nan]
  - val: [nan]
- **order_leak**:
  - train: [nan]
  - val: [nan]


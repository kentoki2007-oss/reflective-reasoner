# Reflective Reasoner - Generalization Experiment Results

**Data:** data/batch1.jsonl  
**CV Method:** split  
**Epochs:** 5  
**Learning Rate:** 0.003  
**Seeds/Folds:** 2  
**Early Stopping:** OFF  
**Batch Size:** 16  
**Strength Cap:** 0.9  

**Held-out order pairs (total):** 0  
**Held-out order pairs per fold:** [0, 0]  

## Summary: Held-Out (Validation) Metrics

| Variant | Final KL Floored (lower better) | Final KL Raw (lower better) | Mean KL Floored (lower better) | Mean KL Raw (lower better) | Argmax Acc (higher better) | Neutral TV (lower better) | Mean VN Entropy (higher better) | Mean Shannon Entropy (higher better) | Mean Norm Shannon Entropy (higher better) | Mean Purity (lower better) | Mean Coherence L1 (lower better) | Mean Strength | Mean Born | Order Gap (higher better) | Order Leak (lower better) |
|---------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|
| quantum | 0.0423 +/- 0.0000 [nan, nan] | 0.0422 +/- 0.0000 [nan, nan] | 0.0586 +/- 0.0000 [nan, nan] | 0.0586 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0074 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 1.6031 +/- 0.0000 [nan, nan] | 0.9961 +/- 0.0000 [nan, nan] | 1.0000 +/- 0.0000 [nan, nan] | 3.9842 +/- 0.0000 [nan, nan] | 0.1280 +/- 0.0000 [nan, nan] | 0.9969 +/- 0.0000 [nan, nan] | 0.0004 +/- 0.0000 [nan, nan] | 0.0002 +/- 0.0000 [nan, nan] |
| commutative | 0.0294 +/- 0.0000 [nan, nan] | 0.0294 +/- 0.0000 [nan, nan] | 0.0495 +/- 0.0000 [nan, nan] | 0.0495 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0008 +/- 0.0000 [nan, nan] | 1.5829 +/- 0.0000 [nan, nan] | 1.5829 +/- 0.0000 [nan, nan] | 0.9835 +/- 0.0000 [nan, nan] | 0.2105 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0162 +/- 0.0000 [nan, nan] | 0.9682 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_low_strength | 0.0397 +/- 0.0000 [nan, nan] | 0.0397 +/- 0.0000 [nan, nan] | 0.0548 +/- 0.0000 [nan, nan] | 0.0547 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0043 +/- 0.0000 [nan, nan] | 1.5711 +/- 0.0000 [nan, nan] | 1.5843 +/- 0.0000 [nan, nan] | 0.9844 +/- 0.0000 [nan, nan] | 0.2158 +/- 0.0000 [nan, nan] | 0.3134 +/- 0.0000 [nan, nan] | 0.0388 +/- 0.0000 [nan, nan] | 0.9410 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_no_coherence | 0.1355 +/- 0.0000 [nan, nan] | 0.1356 +/- 0.0000 [nan, nan] | 0.0939 +/- 0.0000 [nan, nan] | 0.0939 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0358 +/- 0.0000 [nan, nan] | 1.0576 +/- 0.0000 [nan, nan] | 1.5483 +/- 0.0000 [nan, nan] | 0.9620 +/- 0.0000 [nan, nan] | 0.4922 +/- 0.0000 [nan, nan] | 2.0856 +/- 0.0000 [nan, nan] | 0.2084 +/- 0.0000 [nan, nan] | 0.7600 +/- 0.0000 [nan, nan] | 0.0022 +/- 0.0000 [nan, nan] | 0.0034 +/- 0.0000 [nan, nan] |
| do_nothing | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Summary: Training Metrics (for overfitting check)

| Variant | Final KL Floored (lower better) | Final KL Raw (lower better) | Mean KL Floored (lower better) | Mean KL Raw (lower better) | Argmax Acc (higher better) | Neutral TV (lower better) | Mean VN Entropy (higher better) | Mean Shannon Entropy (higher better) | Mean Norm Shannon Entropy (higher better) | Mean Purity (lower better) | Mean Coherence L1 (lower better) | Mean Strength | Mean Born | Order Gap (higher better) | Order Leak (lower better) |
|---------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|
| quantum | 0.0188 +/- 0.0000 [nan, nan] | 0.0188 +/- 0.0000 [nan, nan] | 0.0384 +/- 0.0000 [nan, nan] | 0.0384 +/- 0.0000 [nan, nan] | 0.6667 +/- 0.0000 [nan, nan] | 0.0055 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 1.2374 +/- 0.0000 [nan, nan] | 0.9960 +/- 0.0000 [nan, nan] | 1.0000 +/- 0.0000 [nan, nan] | 2.4910 +/- 0.0000 [nan, nan] | 0.1274 +/- 0.0000 [nan, nan] | 0.9972 +/- 0.0000 [nan, nan] | 0.0006 +/- 0.0000 [nan, nan] | 0.0003 +/- 0.0000 [nan, nan] |
| commutative | 0.0251 +/- 0.0000 [nan, nan] | 0.0251 +/- 0.0000 [nan, nan] | 0.0413 +/- 0.0000 [nan, nan] | 0.0413 +/- 0.0000 [nan, nan] | 0.4167 +/- 0.0000 [nan, nan] | 0.0013 +/- 0.0000 [nan, nan] | 1.2296 +/- 0.0000 [nan, nan] | 1.2296 +/- 0.0000 [nan, nan] | 0.9898 +/- 0.0000 [nan, nan] | 0.2989 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0175 +/- 0.0000 [nan, nan] | 0.9502 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_low_strength | 0.0206 +/- 0.0000 [nan, nan] | 0.0206 +/- 0.0000 [nan, nan] | 0.0392 +/- 0.0000 [nan, nan] | 0.0392 +/- 0.0000 [nan, nan] | 0.5000 +/- 0.0000 [nan, nan] | 0.0052 +/- 0.0000 [nan, nan] | 1.2202 +/- 0.0000 [nan, nan] | 1.2299 +/- 0.0000 [nan, nan] | 0.9899 +/- 0.0000 [nan, nan] | 0.3047 +/- 0.0000 [nan, nan] | 0.2069 +/- 0.0000 [nan, nan] | 0.0308 +/- 0.0000 [nan, nan] | 0.9581 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_no_coherence | 0.3073 +/- 0.0000 [nan, nan] | 0.3077 +/- 0.0000 [nan, nan] | 0.2015 +/- 0.0000 [nan, nan] | 0.2017 +/- 0.0000 [nan, nan] | 0.3333 +/- 0.0000 [nan, nan] | 0.0322 +/- 0.0000 [nan, nan] | 0.1708 +/- 0.0000 [nan, nan] | 1.0080 +/- 0.0000 [nan, nan] | 0.8120 +/- 0.0000 [nan, nan] | 0.9365 +/- 0.0000 [nan, nan] | 1.9160 +/- 0.0000 [nan, nan] | 0.3424 +/- 0.0000 [nan, nan] | 0.7966 +/- 0.0000 [nan, nan] | 0.0079 +/- 0.0000 [nan, nan] | 0.0080 +/- 0.0000 [nan, nan] |
| do_nothing | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Paired Comparison: Quantum - Commutative (per fold, held-out)

| Metric | Mean Diff | Std Diff | 95% CI Lower | 95% CI Upper | Per-Fold Diffs |
|--------|-----------|----------|--------------|--------------|----------------|
| final_kl_floored | 0.0129 | 0.0000 | nan | nan | [0.0129] |
| final_kl_raw | 0.0129 | 0.0000 | nan | nan | [0.0129] |
| argmax_acc | 0.0000 | 0.0000 | nan | nan | [0.0000] |
| order_gap | 0.0004 | 0.0000 | nan | nan | [0.0004] |
| mean_vn_entropy | -1.5829 | 0.0000 | nan | nan | [-1.5829] |
| mean_shannon_entropy | 0.0202 | 0.0000 | nan | nan | [0.0202] |
| mean_purity | 0.7895 | 0.0000 | nan | nan | [0.7895] |
| mean_coherence_l1 | 3.9842 | 0.0000 | nan | nan | [3.9842] |

## Raw Data (per fold)

### quantum

- **final_kl_floored**:
  - train: [0.018814416602253914]
  - val: [0.04225284233689308]
- **final_kl_raw**:
  - train: [0.01881180703639984]
  - val: [0.04224398359656334]
- **mean_kl_floored**:
  - train: [0.038376584649086]
  - val: [0.05856606736779213]
- **mean_kl_raw**:
  - train: [0.0383736714720726]
  - val: [0.05855504795908928]
- **argmax_acc**:
  - train: [0.6666666865348816]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.005518264602869749]
  - val: [0.007420813199132681]
- **mean_vn_entropy**:
  - train: [1.2328870298006223e-06]
  - val: [1.8629662008606829e-06]
- **mean_shannon_entropy**:
  - train: [1.2374380826950073]
  - val: [1.6031156778335571]
- **mean_norm_shannon_entropy**:
  - train: [0.9960207939147949]
  - val: [0.9960718154907227]
- **mean_purity**:
  - train: [1.0]
  - val: [1.0]
- **mean_coherence_l1**:
  - train: [2.4909579753875732]
  - val: [3.9841811656951904]
- **mean_strength**:
  - train: [0.12740793824195862]
  - val: [0.12800881266593933]
- **mean_born**:
  - train: [0.997227668762207]
  - val: [0.9968600869178772]
- **order_gap**:
  - train: [0.0006369706243276596]
  - val: [0.00035081058740615845]
- **order_leak**:
  - train: [0.0002938024699687958]
  - val: [0.0002109333872795105]

### commutative

- **final_kl_floored**:
  - train: [0.025098079815506935]
  - val: [0.02936435304582119]
- **final_kl_raw**:
  - train: [0.025100668892264366]
  - val: [0.029358496889472008]
- **mean_kl_floored**:
  - train: [0.0412578284740448]
  - val: [0.04949596896767616]
- **mean_kl_raw**:
  - train: [0.041258275508880615]
  - val: [0.04948701709508896]
- **argmax_acc**:
  - train: [0.4166666567325592]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.0012827640166506171]
  - val: [0.0007721508736722171]
- **mean_vn_entropy**:
  - train: [1.2296327352523804]
  - val: [1.5828815698623657]
- **mean_shannon_entropy**:
  - train: [1.2296327352523804]
  - val: [1.5828815698623657]
- **mean_norm_shannon_entropy**:
  - train: [0.9897989630699158]
  - val: [0.9834995269775391]
- **mean_purity**:
  - train: [0.2989480793476105]
  - val: [0.21048809587955475]
- **mean_coherence_l1**:
  - train: [2.9802322387695312e-08]
  - val: [7.947286206899662e-08]
- **mean_strength**:
  - train: [0.017508070915937424]
  - val: [0.016174089163541794]
- **mean_born**:
  - train: [0.9502460956573486]
  - val: [0.968181848526001]
- **order_gap**:
  - train: [6.705522537231445e-08]
  - val: [4.470348358154297e-08]
- **order_leak**:
  - train: [3.725290298461914e-08]
  - val: [2.2351741790771484e-08]

### ablation_low_strength

- **final_kl_floored**:
  - train: [0.02063433825969696]
  - val: [0.03966591879725456]
- **final_kl_raw**:
  - train: [0.020635219290852547]
  - val: [0.0396653451025486]
- **mean_kl_floored**:
  - train: [0.039176058024168015]
  - val: [0.05475196987390518]
- **mean_kl_raw**:
  - train: [0.03917558491230011]
  - val: [0.05474557727575302]
- **argmax_acc**:
  - train: [0.5]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.005237655248492956]
  - val: [0.004266567528247833]
- **mean_vn_entropy**:
  - train: [1.2201720476150513]
  - val: [1.5710872411727905]
- **mean_shannon_entropy**:
  - train: [1.2299352884292603]
  - val: [1.5843108892440796]
- **mean_norm_shannon_entropy**:
  - train: [0.9898863434791565]
  - val: [0.9843876957893372]
- **mean_purity**:
  - train: [0.3047197759151459]
  - val: [0.21577590703964233]
- **mean_coherence_l1**:
  - train: [0.2068680077791214]
  - val: [0.3133842647075653]
- **mean_strength**:
  - train: [0.030815796926617622]
  - val: [0.038782406598329544]
- **mean_born**:
  - train: [0.9580822587013245]
  - val: [0.9409833550453186]
- **order_gap**:
  - train: [5.055218935012817e-06]
  - val: [4.135072231292725e-06]
- **order_leak**:
  - train: [2.0582228899002075e-06]
  - val: [3.7848949432373047e-06]

### ablation_no_coherence

- **final_kl_floored**:
  - train: [0.30732646584510803]
  - val: [0.13548283278942108]
- **final_kl_raw**:
  - train: [0.3077327609062195]
  - val: [0.13555561006069183]
- **mean_kl_floored**:
  - train: [0.20146544277668]
  - val: [0.09387965500354767]
- **mean_kl_raw**:
  - train: [0.20166310667991638]
  - val: [0.09390028566122055]
- **argmax_acc**:
  - train: [0.3333333432674408]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.03217817842960358]
  - val: [0.0358407236635685]
- **mean_vn_entropy**:
  - train: [0.17082679271697998]
  - val: [1.05756676197052]
- **mean_shannon_entropy**:
  - train: [1.0079509019851685]
  - val: [1.5482970476150513]
- **mean_norm_shannon_entropy**:
  - train: [0.812012255191803]
  - val: [0.9620110392570496]
- **mean_purity**:
  - train: [0.9365368485450745]
  - val: [0.4921981394290924]
- **mean_coherence_l1**:
  - train: [1.9159690141677856]
  - val: [2.085587978363037]
- **mean_strength**:
  - train: [0.3424470126628876]
  - val: [0.2083577960729599]
- **mean_born**:
  - train: [0.7965610027313232]
  - val: [0.7600467801094055]
- **order_gap**:
  - train: [0.007932603359222412]
  - val: [0.002198982983827591]
- **order_leak**:
  - train: [0.008002696558833122]
  - val: [0.003387797623872757]


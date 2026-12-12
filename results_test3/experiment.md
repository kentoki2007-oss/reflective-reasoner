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
| quantum | 0.0431 +/- 0.0000 [nan, nan] | 0.0431 +/- 0.0000 [nan, nan] | 0.0592 +/- 0.0000 [nan, nan] | 0.0592 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0074 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 1.6020 +/- 0.0000 [nan, nan] | 0.9954 +/- 0.0000 [nan, nan] | 1.0000 +/- 0.0000 [nan, nan] | 3.9815 +/- 0.0000 [nan, nan] | 0.1726 +/- 0.0000 [nan, nan] | 0.9984 +/- 0.0000 [nan, nan] | 0.0007 +/- 0.0000 [nan, nan] | 0.0001 +/- 0.0000 [nan, nan] |
| commutative | 0.0300 +/- 0.0000 [nan, nan] | 0.0300 +/- 0.0000 [nan, nan] | 0.0498 +/- 0.0000 [nan, nan] | 0.0498 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0008 +/- 0.0000 [nan, nan] | 1.5830 +/- 0.0000 [nan, nan] | 1.5830 +/- 0.0000 [nan, nan] | 0.9836 +/- 0.0000 [nan, nan] | 0.2105 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0175 +/- 0.0000 [nan, nan] | 0.9655 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_low_strength | 0.0464 +/- 0.0000 [nan, nan] | 0.0464 +/- 0.0000 [nan, nan] | 0.0584 +/- 0.0000 [nan, nan] | 0.0584 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0049 +/- 0.0000 [nan, nan] | 1.5805 +/- 0.0000 [nan, nan] | 1.5883 +/- 0.0000 [nan, nan] | 0.9869 +/- 0.0000 [nan, nan] | 0.2117 +/- 0.0000 [nan, nan] | 0.2101 +/- 0.0000 [nan, nan] | 0.0355 +/- 0.0000 [nan, nan] | 0.9444 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_no_coherence | 0.0347 +/- 0.0000 [nan, nan] | 0.0347 +/- 0.0000 [nan, nan] | 0.0520 +/- 0.0000 [nan, nan] | 0.0520 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0047 +/- 0.0000 [nan, nan] | 1.3336 +/- 0.0000 [nan, nan] | 1.5902 +/- 0.0000 [nan, nan] | 0.9881 +/- 0.0000 [nan, nan] | 0.3384 +/- 0.0000 [nan, nan] | 1.6094 +/- 0.0000 [nan, nan] | 0.1371 +/- 0.0000 [nan, nan] | 0.8258 +/- 0.0000 [nan, nan] | 0.0001 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| do_nothing | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Summary: Training Metrics (for overfitting check)

| Variant | Final KL Floored (lower better) | Final KL Raw (lower better) | Mean KL Floored (lower better) | Mean KL Raw (lower better) | Argmax Acc (higher better) | Neutral TV (lower better) | Mean VN Entropy (higher better) | Mean Shannon Entropy (higher better) | Mean Norm Shannon Entropy (higher better) | Mean Purity (lower better) | Mean Coherence L1 (lower better) | Mean Strength | Mean Born | Order Gap (higher better) | Order Leak (lower better) |
|---------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|
| quantum | 0.0228 +/- 0.0000 [nan, nan] | 0.0228 +/- 0.0000 [nan, nan] | 0.0403 +/- 0.0000 [nan, nan] | 0.0403 +/- 0.0000 [nan, nan] | 0.4167 +/- 0.0000 [nan, nan] | 0.0063 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 1.2386 +/- 0.0000 [nan, nan] | 0.9969 +/- 0.0000 [nan, nan] | 1.0000 +/- 0.0000 [nan, nan] | 2.4932 +/- 0.0000 [nan, nan] | 0.1621 +/- 0.0000 [nan, nan] | 0.9982 +/- 0.0000 [nan, nan] | 0.0009 +/- 0.0000 [nan, nan] | 0.0005 +/- 0.0000 [nan, nan] |
| commutative | 0.0233 +/- 0.0000 [nan, nan] | 0.0233 +/- 0.0000 [nan, nan] | 0.0405 +/- 0.0000 [nan, nan] | 0.0405 +/- 0.0000 [nan, nan] | 0.4167 +/- 0.0000 [nan, nan] | 0.0014 +/- 0.0000 [nan, nan] | 1.2286 +/- 0.0000 [nan, nan] | 1.2286 +/- 0.0000 [nan, nan] | 0.9891 +/- 0.0000 [nan, nan] | 0.2995 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0131 +/- 0.0000 [nan, nan] | 0.9631 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_low_strength | 0.0129 +/- 0.0000 [nan, nan] | 0.0128 +/- 0.0000 [nan, nan] | 0.0341 +/- 0.0000 [nan, nan] | 0.0341 +/- 0.0000 [nan, nan] | 0.5000 +/- 0.0000 [nan, nan] | 0.0059 +/- 0.0000 [nan, nan] | 1.2170 +/- 0.0000 [nan, nan] | 1.2295 +/- 0.0000 [nan, nan] | 0.9896 +/- 0.0000 [nan, nan] | 0.3064 +/- 0.0000 [nan, nan] | 0.1956 +/- 0.0000 [nan, nan] | 0.0396 +/- 0.0000 [nan, nan] | 0.9458 +/- 0.0000 [nan, nan] | 0.0001 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_no_coherence | 0.0175 +/- 0.0000 [nan, nan] | 0.0175 +/- 0.0000 [nan, nan] | 0.0377 +/- 0.0000 [nan, nan] | 0.0377 +/- 0.0000 [nan, nan] | 0.5833 +/- 0.0000 [nan, nan] | 0.0064 +/- 0.0000 [nan, nan] | 0.9275 +/- 0.0000 [nan, nan] | 1.2318 +/- 0.0000 [nan, nan] | 0.9915 +/- 0.0000 [nan, nan] | 0.4951 +/- 0.0000 [nan, nan] | 1.3188 +/- 0.0000 [nan, nan] | 0.1401 +/- 0.0000 [nan, nan] | 0.8535 +/- 0.0000 [nan, nan] | 0.0001 +/- 0.0000 [nan, nan] | 0.0001 +/- 0.0000 [nan, nan] |
| do_nothing | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Paired Comparison: Quantum - Commutative (per fold, held-out)

| Metric | Mean Diff | Std Diff | 95% CI Lower | 95% CI Upper | Per-Fold Diffs |
|--------|-----------|----------|--------------|--------------|----------------|
| final_kl_floored | 0.0131 | 0.0000 | nan | nan | [0.0131] |
| final_kl_raw | 0.0131 | 0.0000 | nan | nan | [0.0131] |
| argmax_acc | 0.0000 | 0.0000 | nan | nan | [0.0000] |
| order_gap | 0.0007 | 0.0000 | nan | nan | [0.0007] |
| mean_vn_entropy | -1.5830 | 0.0000 | nan | nan | [-1.5830] |
| mean_shannon_entropy | 0.0190 | 0.0000 | nan | nan | [0.0190] |
| mean_purity | 0.7895 | 0.0000 | nan | nan | [0.7895] |
| mean_coherence_l1 | 3.9815 | 0.0000 | nan | nan | [3.9815] |

## Raw Data (per fold)

### quantum

- **final_kl_floored**:
  - train: [0.022842539474368095]
  - val: [0.043144211173057556]
- **final_kl_raw**:
  - train: [0.02284100092947483]
  - val: [0.04313625767827034]
- **mean_kl_floored**:
  - train: [0.04025823250412941]
  - val: [0.059204086661338806]
- **mean_kl_raw**:
  - train: [0.04025570675730705]
  - val: [0.05919366702437401]
- **argmax_acc**:
  - train: [0.4166666567325592]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.006297504063695669]
  - val: [0.00737588619813323]
- **mean_vn_entropy**:
  - train: [1.2087180039088707e-06]
  - val: [1.069467202796659e-06]
- **mean_shannon_entropy**:
  - train: [1.2386093139648438]
  - val: [1.6020246744155884]
- **mean_norm_shannon_entropy**:
  - train: [0.996879518032074]
  - val: [0.9953939914703369]
- **mean_purity**:
  - train: [1.0]
  - val: [1.0]
- **mean_coherence_l1**:
  - train: [2.4932146072387695]
  - val: [3.9815285205841064]
- **mean_strength**:
  - train: [0.162080779671669]
  - val: [0.17255306243896484]
- **mean_born**:
  - train: [0.9981576800346375]
  - val: [0.9984247088432312]
- **order_gap**:
  - train: [0.000921277329325676]
  - val: [0.0006822645664215088]
- **order_leak**:
  - train: [0.00045077502727508545]
  - val: [0.00010906904935836792]

### commutative

- **final_kl_floored**:
  - train: [0.02331128902733326]
  - val: [0.03002997487783432]
- **final_kl_raw**:
  - train: [0.02331363409757614]
  - val: [0.030024470761418343]
- **mean_kl_floored**:
  - train: [0.04045015200972557]
  - val: [0.04979735612869263]
- **mean_kl_raw**:
  - train: [0.040450550615787506]
  - val: [0.049788571894168854]
- **argmax_acc**:
  - train: [0.4166666567325592]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.0014003254473209381]
  - val: [0.000760721683036536]
- **mean_vn_entropy**:
  - train: [1.228632926940918]
  - val: [1.5830117464065552]
- **mean_shannon_entropy**:
  - train: [1.228632926940918]
  - val: [1.5830119848251343]
- **mean_norm_shannon_entropy**:
  - train: [0.9891064167022705]
  - val: [0.9835805296897888]
- **mean_purity**:
  - train: [0.29945263266563416]
  - val: [0.21045196056365967]
- **mean_coherence_l1**:
  - train: [2.9802322387695312e-08]
  - val: [0.0]
- **mean_strength**:
  - train: [0.01307811588048935]
  - val: [0.017530251294374466]
- **mean_born**:
  - train: [0.963122546672821]
  - val: [0.965481162071228]
- **order_gap**:
  - train: [2.9802322387695312e-08]
  - val: [7.450580596923828e-08]
- **order_leak**:
  - train: [2.60770320892334e-08]
  - val: [9.685754776000977e-08]

### ablation_low_strength

- **final_kl_floored**:
  - train: [0.012851581908762455]
  - val: [0.046418577432632446]
- **final_kl_raw**:
  - train: [0.012849693186581135]
  - val: [0.046420127153396606]
- **mean_kl_floored**:
  - train: [0.03406503424048424]
  - val: [0.05843242630362511]
- **mean_kl_raw**:
  - train: [0.03406253829598427]
  - val: [0.05842689797282219]
- **argmax_acc**:
  - train: [0.5]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.005857571959495544]
  - val: [0.004851361270993948]
- **mean_vn_entropy**:
  - train: [1.2169668674468994]
  - val: [1.5805001258850098]
- **mean_shannon_entropy**:
  - train: [1.2295221090316772]
  - val: [1.5882774591445923]
- **mean_norm_shannon_entropy**:
  - train: [0.9896268248558044]
  - val: [0.9868523478507996]
- **mean_purity**:
  - train: [0.3064112067222595]
  - val: [0.21167682111263275]
- **mean_coherence_l1**:
  - train: [0.19555240869522095]
  - val: [0.21011336147785187]
- **mean_strength**:
  - train: [0.03961918503046036]
  - val: [0.03554023057222366]
- **mean_born**:
  - train: [0.9458438754081726]
  - val: [0.944378674030304]
- **order_gap**:
  - train: [6.423890590667725e-05]
  - val: [1.2040138244628906e-05]
- **order_leak**:
  - train: [9.417533874511719e-06]
  - val: [5.647540092468262e-06]

### ablation_no_coherence

- **final_kl_floored**:
  - train: [0.01753396913409233]
  - val: [0.03469441458582878]
- **final_kl_raw**:
  - train: [0.01753293350338936]
  - val: [0.03468786180019379]
- **mean_kl_floored**:
  - train: [0.03769941255450249]
  - val: [0.05200912058353424]
- **mean_kl_raw**:
  - train: [0.037698183208703995]
  - val: [0.05199991539120674]
- **argmax_acc**:
  - train: [0.5833333134651184]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.006393360439687967]
  - val: [0.004725684877485037]
- **mean_vn_entropy**:
  - train: [0.9275235533714294]
  - val: [1.3335682153701782]
- **mean_shannon_entropy**:
  - train: [1.2318118810653687]
  - val: [1.5902262926101685]
- **mean_norm_shannon_entropy**:
  - train: [0.9915089011192322]
  - val: [0.9880630970001221]
- **mean_purity**:
  - train: [0.4950929582118988]
  - val: [0.3383656442165375]
- **mean_coherence_l1**:
  - train: [1.3188236951828003]
  - val: [1.6093835830688477]
- **mean_strength**:
  - train: [0.14007510244846344]
  - val: [0.1370924562215805]
- **mean_born**:
  - train: [0.8535181879997253]
  - val: [0.8258112072944641]
- **order_gap**:
  - train: [0.0001373719424009323]
  - val: [6.698817014694214e-05]
- **order_leak**:
  - train: [7.272697985172272e-05]
  - val: [4.302710294723511e-05]


# Reflective Reasoner - Generalization Experiment Results

**Data:** data/all.jsonl  
**CV Method:** split  
**Epochs:** 30  
**Learning Rate:** 0.003  
**Seeds/Folds:** 1  
**Early Stopping:** OFF  
**Batch Size:** 4  
**Strength Cap:** 0.9  

**Held-out order pairs (total):** 0  
**Held-out order pairs per fold:** [0]  

## Summary: Held-Out (Validation) Metrics

| Variant | Final KL Floored (lower better) | Final KL Raw (lower better) | Mean KL Floored (lower better) | Mean KL Raw (lower better) | Argmax Acc (higher better) | Neutral TV (lower better) | Mean VN Entropy (higher better) | Mean Shannon Entropy (higher better) | Mean Norm Shannon Entropy (higher better) | Mean Purity (lower better) | Mean Coherence L1 (lower better) | Mean Strength | Mean Born | Order Gap (higher better) | Order Leak (lower better) |
|---------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|
| quantum | 0.0340 +/- 0.0000 [nan, nan] | 0.0340 +/- 0.0000 [nan, nan] | 0.0528 +/- 0.0000 [nan, nan] | 0.0528 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0021 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 1.5928 +/- 0.0000 [nan, nan] | 0.9897 +/- 0.0000 [nan, nan] | 1.0000 +/- 0.0000 [nan, nan] | 3.9582 +/- 0.0000 [nan, nan] | 0.0545 +/- 0.0000 [nan, nan] | 0.9992 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0001 +/- 0.0000 [nan, nan] |
| commutative | 0.0316 +/- 0.0000 [nan, nan] | 0.0316 +/- 0.0000 [nan, nan] | 0.0506 +/- 0.0000 [nan, nan] | 0.0506 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0015 +/- 0.0000 [nan, nan] | 1.5833 +/- 0.0000 [nan, nan] | 1.5833 +/- 0.0000 [nan, nan] | 0.9838 +/- 0.0000 [nan, nan] | 0.2103 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0239 +/- 0.0000 [nan, nan] | 0.9530 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_low_strength | 0.0308 +/- 0.0000 [nan, nan] | 0.0308 +/- 0.0000 [nan, nan] | 0.0502 +/- 0.0000 [nan, nan] | 0.0502 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0020 +/- 0.0000 [nan, nan] | 1.4668 +/- 0.0000 [nan, nan] | 1.5860 +/- 0.0000 [nan, nan] | 0.9855 +/- 0.0000 [nan, nan] | 0.2669 +/- 0.0000 [nan, nan] | 1.0658 +/- 0.0000 [nan, nan] | 0.0984 +/- 0.0000 [nan, nan] | 0.8653 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_no_coherence | 0.0350 +/- 0.0000 [nan, nan] | 0.0350 +/- 0.0000 [nan, nan] | 0.0521 +/- 0.0000 [nan, nan] | 0.0521 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0025 +/- 0.0000 [nan, nan] | 1.4758 +/- 0.0000 [nan, nan] | 1.5846 +/- 0.0000 [nan, nan] | 0.9846 +/- 0.0000 [nan, nan] | 0.2623 +/- 0.0000 [nan, nan] | 1.0132 +/- 0.0000 [nan, nan] | 0.0946 +/- 0.0000 [nan, nan] | 0.8698 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| do_nothing | 0.0307 +/- 0.0080 [0.0261, 0.0400] | 0.0307 +/- 0.0080 [0.0261, 0.0400] | 0.0307 +/- 0.0080 [0.0261, 0.0400] | 0.0307 +/- 0.0080 [0.0261, 0.0400] | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Summary: Training Metrics (for overfitting check)

| Variant | Final KL Floored (lower better) | Final KL Raw (lower better) | Mean KL Floored (lower better) | Mean KL Raw (lower better) | Argmax Acc (higher better) | Neutral TV (lower better) | Mean VN Entropy (higher better) | Mean Shannon Entropy (higher better) | Mean Norm Shannon Entropy (higher better) | Mean Purity (lower better) | Mean Coherence L1 (lower better) | Mean Strength | Mean Born | Order Gap (higher better) | Order Leak (lower better) |
|---------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|
| quantum | 0.0205 +/- 0.0000 [nan, nan] | 0.0205 +/- 0.0000 [nan, nan] | 0.0394 +/- 0.0000 [nan, nan] | 0.0394 +/- 0.0000 [nan, nan] | 0.3333 +/- 0.0000 [nan, nan] | 0.0041 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 1.2344 +/- 0.0000 [nan, nan] | 0.9935 +/- 0.0000 [nan, nan] | 1.0000 +/- 0.0000 [nan, nan] | 2.4856 +/- 0.0000 [nan, nan] | 0.0796 +/- 0.0000 [nan, nan] | 0.9985 +/- 0.0000 [nan, nan] | 0.0012 +/- 0.0000 [nan, nan] | 0.0008 +/- 0.0000 [nan, nan] |
| commutative | 0.0212 +/- 0.0000 [nan, nan] | 0.0212 +/- 0.0000 [nan, nan] | 0.0391 +/- 0.0000 [nan, nan] | 0.0391 +/- 0.0000 [nan, nan] | 0.5833 +/- 0.0000 [nan, nan] | 0.0029 +/- 0.0000 [nan, nan] | 1.2307 +/- 0.0000 [nan, nan] | 1.2307 +/- 0.0000 [nan, nan] | 0.9906 +/- 0.0000 [nan, nan] | 0.2983 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0176 +/- 0.0000 [nan, nan] | 0.9499 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_low_strength | 0.0187 +/- 0.0000 [nan, nan] | 0.0187 +/- 0.0000 [nan, nan] | 0.0377 +/- 0.0000 [nan, nan] | 0.0377 +/- 0.0000 [nan, nan] | 0.5833 +/- 0.0000 [nan, nan] | 0.0053 +/- 0.0000 [nan, nan] | 1.1040 +/- 0.0000 [nan, nan] | 1.2327 +/- 0.0000 [nan, nan] | 0.9921 +/- 0.0000 [nan, nan] | 0.3781 +/- 0.0000 [nan, nan] | 0.8328 +/- 0.0000 [nan, nan] | 0.0920 +/- 0.0000 [nan, nan] | 0.8910 +/- 0.0000 [nan, nan] | 0.0001 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_no_coherence | 0.0197 +/- 0.0000 [nan, nan] | 0.0197 +/- 0.0000 [nan, nan] | 0.0391 +/- 0.0000 [nan, nan] | 0.0391 +/- 0.0000 [nan, nan] | 0.3333 +/- 0.0000 [nan, nan] | 0.0051 +/- 0.0000 [nan, nan] | 1.0954 +/- 0.0000 [nan, nan] | 1.2286 +/- 0.0000 [nan, nan] | 0.9889 +/- 0.0000 [nan, nan] | 0.3908 +/- 0.0000 [nan, nan] | 0.7159 +/- 0.0000 [nan, nan] | 0.0863 +/- 0.0000 [nan, nan] | 0.9047 +/- 0.0000 [nan, nan] | 0.0002 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| do_nothing | 0.0307 +/- 0.0080 [0.0261, 0.0400] | 0.0307 +/- 0.0080 [0.0261, 0.0400] | 0.0307 +/- 0.0080 [0.0261, 0.0400] | 0.0307 +/- 0.0080 [0.0261, 0.0400] | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Paired Comparison: Quantum - Commutative (per fold, held-out)

| Metric | Mean Diff | Std Diff | 95% CI Lower | 95% CI Upper | Per-Fold Diffs |
|--------|-----------|----------|--------------|--------------|----------------|
| final_kl_floored | 0.0025 | 0.0000 | nan | nan | [0.0025] |
| final_kl_raw | 0.0024 | 0.0000 | nan | nan | [0.0024] |
| argmax_acc | 0.0000 | 0.0000 | nan | nan | [0.0000] |
| order_gap | 0.0000 | 0.0000 | nan | nan | [0.0000] |
| mean_vn_entropy | -1.5833 | 0.0000 | nan | nan | [-1.5833] |
| mean_shannon_entropy | 0.0095 | 0.0000 | nan | nan | [0.0095] |
| mean_purity | 0.7897 | 0.0000 | nan | nan | [0.7897] |
| mean_coherence_l1 | 3.9582 | 0.0000 | nan | nan | [3.9582] |

## Raw Data (per fold)

### quantum

- **final_kl_floored**:
  - train: [0.020457753911614418]
  - val: [0.034031942486763]
- **final_kl_raw**:
  - train: [0.020457057282328606]
  - val: [0.034023772925138474]
- **mean_kl_floored**:
  - train: [0.03938153386116028]
  - val: [0.052816566079854965]
- **mean_kl_raw**:
  - train: [0.039380066096782684]
  - val: [0.05280628427863121]
- **argmax_acc**:
  - train: [0.3333333432674408]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.0041306051425635815]
  - val: [0.0020875930786132812]
- **mean_vn_entropy**:
  - train: [3.952356166792015e-07]
  - val: [6.938125807209872e-07]
- **mean_shannon_entropy**:
  - train: [1.2343755960464478]
  - val: [1.5927915573120117]
- **mean_norm_shannon_entropy**:
  - train: [0.9935154914855957]
  - val: [0.9896569848060608]
- **mean_purity**:
  - train: [1.0]
  - val: [1.0]
- **mean_coherence_l1**:
  - train: [2.485626459121704]
  - val: [3.9581692218780518]
- **mean_strength**:
  - train: [0.07963132858276367]
  - val: [0.05448537319898605]
- **mean_born**:
  - train: [0.9985015988349915]
  - val: [0.9992106556892395]
- **order_gap**:
  - train: [0.0012244954705238342]
  - val: [3.425031900405884e-05]
- **order_leak**:
  - train: [0.0008168909698724747]
  - val: [6.535649299621582e-05]

### commutative

- **final_kl_floored**:
  - train: [0.021155714988708496]
  - val: [0.031579140573740005]
- **final_kl_raw**:
  - train: [0.021156558766961098]
  - val: [0.03157438337802887]
- **mean_kl_floored**:
  - train: [0.039082303643226624]
  - val: [0.05063913017511368]
- **mean_kl_raw**:
  - train: [0.03908167779445648]
  - val: [0.05063072592020035]
- **argmax_acc**:
  - train: [0.5833333134651184]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.002917534438893199]
  - val: [0.0014572888612747192]
- **mean_vn_entropy**:
  - train: [1.2307419776916504]
  - val: [1.5833077430725098]
- **mean_shannon_entropy**:
  - train: [1.23074209690094]
  - val: [1.5833077430725098]
- **mean_norm_shannon_entropy**:
  - train: [0.9906131625175476]
  - val: [0.9837644100189209]
- **mean_purity**:
  - train: [0.29829710721969604]
  - val: [0.21034765243530273]
- **mean_coherence_l1**:
  - train: [0.0]
  - val: [0.0]
- **mean_strength**:
  - train: [0.01760929636657238]
  - val: [0.023861635476350784]
- **mean_born**:
  - train: [0.949946939945221]
  - val: [0.9530113935470581]
- **order_gap**:
  - train: [3.725290298461914e-08]
  - val: [4.470348358154297e-08]
- **order_leak**:
  - train: [2.9802322387695312e-08]
  - val: [2.9802322387695312e-08]

### ablation_low_strength

- **final_kl_floored**:
  - train: [0.018725819885730743]
  - val: [0.030757388100028038]
- **final_kl_raw**:
  - train: [0.0187248345464468]
  - val: [0.030750475823879242]
- **mean_kl_floored**:
  - train: [0.03772785887122154]
  - val: [0.050236184149980545]
- **mean_kl_raw**:
  - train: [0.03772621974349022]
  - val: [0.050226833671331406]
- **argmax_acc**:
  - train: [0.5833333134651184]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.0053277094848454]
  - val: [0.002007509348914027]
- **mean_vn_entropy**:
  - train: [1.1039972305297852]
  - val: [1.4668492078781128]
- **mean_shannon_entropy**:
  - train: [1.232688546180725]
  - val: [1.5860487222671509]
- **mean_norm_shannon_entropy**:
  - train: [0.9920597076416016]
  - val: [0.9854676127433777]
- **mean_purity**:
  - train: [0.3780786991119385]
  - val: [0.26692694425582886]
- **mean_coherence_l1**:
  - train: [0.8328120708465576]
  - val: [1.0658477544784546]
- **mean_strength**:
  - train: [0.09198358654975891]
  - val: [0.09835340827703476]
- **mean_born**:
  - train: [0.8910167217254639]
  - val: [0.8652800917625427]
- **order_gap**:
  - train: [7.353723049163818e-05]
  - val: [4.120171070098877e-05]
- **order_leak**:
  - train: [3.145821392536163e-05]
  - val: [3.238022327423096e-05]

### ablation_no_coherence

- **final_kl_floored**:
  - train: [0.019683975726366043]
  - val: [0.034972671419382095]
- **final_kl_raw**:
  - train: [0.019685173407197]
  - val: [0.034969229251146317]
- **mean_kl_floored**:
  - train: [0.03912533447146416]
  - val: [0.05214284360408783]
- **mean_kl_raw**:
  - train: [0.039125218987464905]
  - val: [0.05213511735200882]
- **argmax_acc**:
  - train: [0.3333333432674408]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.005088482052087784]
  - val: [0.002476535737514496]
- **mean_vn_entropy**:
  - train: [1.0954254865646362]
  - val: [1.4757709503173828]
- **mean_shannon_entropy**:
  - train: [1.2285538911819458]
  - val: [1.5846036672592163]
- **mean_norm_shannon_entropy**:
  - train: [0.9889225363731384]
  - val: [0.9845695495605469]
- **mean_purity**:
  - train: [0.3908271789550781]
  - val: [0.26234421133995056]
- **mean_coherence_l1**:
  - train: [0.7158858776092529]
  - val: [1.0131657123565674]
- **mean_strength**:
  - train: [0.08625283092260361]
  - val: [0.09457913041114807]
- **mean_born**:
  - train: [0.9046939015388489]
  - val: [0.8697564601898193]
- **order_gap**:
  - train: [0.00021679513156414032]
  - val: [2.714991569519043e-05]
- **order_leak**:
  - train: [3.55355441570282e-05]
  - val: [1.6063451766967773e-05]


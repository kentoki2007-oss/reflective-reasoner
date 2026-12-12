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
| quantum | 0.0402 +/- 0.0000 [nan, nan] | 0.0402 +/- 0.0000 [nan, nan] | 0.0569 +/- 0.0000 [nan, nan] | 0.0569 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0068 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 1.6012 +/- 0.0000 [nan, nan] | 0.9949 +/- 0.0000 [nan, nan] | 1.0000 +/- 0.0000 [nan, nan] | 3.9794 +/- 0.0000 [nan, nan] | 0.1155 +/- 0.0000 [nan, nan] | 0.9983 +/- 0.0000 [nan, nan] | 0.0002 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| commutative | 0.0293 +/- 0.0000 [nan, nan] | 0.0293 +/- 0.0000 [nan, nan] | 0.0496 +/- 0.0000 [nan, nan] | 0.0495 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0005 +/- 0.0000 [nan, nan] | 1.5841 +/- 0.0000 [nan, nan] | 1.5841 +/- 0.0000 [nan, nan] | 0.9842 +/- 0.0000 [nan, nan] | 0.2101 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0141 +/- 0.0000 [nan, nan] | 0.9719 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_low_strength | 0.0448 +/- 0.0000 [nan, nan] | 0.0448 +/- 0.0000 [nan, nan] | 0.0575 +/- 0.0000 [nan, nan] | 0.0575 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0069 +/- 0.0000 [nan, nan] | 1.5723 +/- 0.0000 [nan, nan] | 1.5797 +/- 0.0000 [nan, nan] | 0.9815 +/- 0.0000 [nan, nan] | 0.2153 +/- 0.0000 [nan, nan] | 0.1717 +/- 0.0000 [nan, nan] | 0.0343 +/- 0.0000 [nan, nan] | 0.9478 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_no_coherence | 0.0252 +/- 0.0000 [nan, nan] | 0.0252 +/- 0.0000 [nan, nan] | 0.0476 +/- 0.0000 [nan, nan] | 0.0476 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0091 +/- 0.0000 [nan, nan] | 1.3207 +/- 0.0000 [nan, nan] | 1.5792 +/- 0.0000 [nan, nan] | 0.9812 +/- 0.0000 [nan, nan] | 0.3453 +/- 0.0000 [nan, nan] | 1.6032 +/- 0.0000 [nan, nan] | 0.1381 +/- 0.0000 [nan, nan] | 0.8262 +/- 0.0000 [nan, nan] | 0.0003 +/- 0.0000 [nan, nan] | 0.0003 +/- 0.0000 [nan, nan] |
| do_nothing | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Summary: Training Metrics (for overfitting check)

| Variant | Final KL Floored (lower better) | Final KL Raw (lower better) | Mean KL Floored (lower better) | Mean KL Raw (lower better) | Argmax Acc (higher better) | Neutral TV (lower better) | Mean VN Entropy (higher better) | Mean Shannon Entropy (higher better) | Mean Norm Shannon Entropy (higher better) | Mean Purity (lower better) | Mean Coherence L1 (lower better) | Mean Strength | Mean Born | Order Gap (higher better) | Order Leak (lower better) |
|---------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|
| quantum | 0.0183 +/- 0.0000 [nan, nan] | 0.0183 +/- 0.0000 [nan, nan] | 0.0375 +/- 0.0000 [nan, nan] | 0.0375 +/- 0.0000 [nan, nan] | 0.5833 +/- 0.0000 [nan, nan] | 0.0073 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 1.2365 +/- 0.0000 [nan, nan] | 0.9953 +/- 0.0000 [nan, nan] | 1.0000 +/- 0.0000 [nan, nan] | 2.4891 +/- 0.0000 [nan, nan] | 0.1158 +/- 0.0000 [nan, nan] | 0.9970 +/- 0.0000 [nan, nan] | 0.0009 +/- 0.0000 [nan, nan] | 0.0003 +/- 0.0000 [nan, nan] |
| commutative | 0.0267 +/- 0.0000 [nan, nan] | 0.0267 +/- 0.0000 [nan, nan] | 0.0420 +/- 0.0000 [nan, nan] | 0.0420 +/- 0.0000 [nan, nan] | 0.4167 +/- 0.0000 [nan, nan] | 0.0009 +/- 0.0000 [nan, nan] | 1.2267 +/- 0.0000 [nan, nan] | 1.2267 +/- 0.0000 [nan, nan] | 0.9877 +/- 0.0000 [nan, nan] | 0.3005 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0163 +/- 0.0000 [nan, nan] | 0.9544 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_low_strength | 0.0219 +/- 0.0000 [nan, nan] | 0.0219 +/- 0.0000 [nan, nan] | 0.0397 +/- 0.0000 [nan, nan] | 0.0397 +/- 0.0000 [nan, nan] | 0.3333 +/- 0.0000 [nan, nan] | 0.0041 +/- 0.0000 [nan, nan] | 1.2195 +/- 0.0000 [nan, nan] | 1.2283 +/- 0.0000 [nan, nan] | 0.9887 +/- 0.0000 [nan, nan] | 0.3050 +/- 0.0000 [nan, nan] | 0.1978 +/- 0.0000 [nan, nan] | 0.0299 +/- 0.0000 [nan, nan] | 0.9593 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_no_coherence | 0.0288 +/- 0.0000 [nan, nan] | 0.0288 +/- 0.0000 [nan, nan] | 0.0424 +/- 0.0000 [nan, nan] | 0.0424 +/- 0.0000 [nan, nan] | 0.5000 +/- 0.0000 [nan, nan] | 0.0144 +/- 0.0000 [nan, nan] | 0.6856 +/- 0.0000 [nan, nan] | 1.2338 +/- 0.0000 [nan, nan] | 0.9934 +/- 0.0000 [nan, nan] | 0.6537 +/- 0.0000 [nan, nan] | 1.7594 +/- 0.0000 [nan, nan] | 0.1965 +/- 0.0000 [nan, nan] | 0.8225 +/- 0.0000 [nan, nan] | 0.0029 +/- 0.0000 [nan, nan] | 0.0006 +/- 0.0000 [nan, nan] |
| do_nothing | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Paired Comparison: Quantum - Commutative (per fold, held-out)

| Metric | Mean Diff | Std Diff | 95% CI Lower | 95% CI Upper | Per-Fold Diffs |
|--------|-----------|----------|--------------|--------------|----------------|
| final_kl_floored | 0.0109 | 0.0000 | nan | nan | [0.0109] |
| final_kl_raw | 0.0109 | 0.0000 | nan | nan | [0.0109] |
| argmax_acc | 0.0000 | 0.0000 | nan | nan | [0.0000] |
| order_gap | 0.0002 | 0.0000 | nan | nan | [0.0002] |
| mean_vn_entropy | -1.5841 | 0.0000 | nan | nan | [-1.5841] |
| mean_shannon_entropy | 0.0171 | 0.0000 | nan | nan | [0.0171] |
| mean_purity | 0.7899 | 0.0000 | nan | nan | [0.7899] |
| mean_coherence_l1 | 3.9794 | 0.0000 | nan | nan | [3.9794] |

## Raw Data (per fold)

### quantum

- **final_kl_floored**:
  - train: [0.01834609918296337]
  - val: [0.04020940139889717]
- **final_kl_raw**:
  - train: [0.018343670293688774]
  - val: [0.040200430899858475]
- **mean_kl_floored**:
  - train: [0.03749502822756767]
  - val: [0.05692442134022713]
- **mean_kl_raw**:
  - train: [0.03749198094010353]
  - val: [0.05691337212920189]
- **argmax_acc**:
  - train: [0.5833333134651184]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.007260199636220932]
  - val: [0.006843842566013336]
- **mean_vn_entropy**:
  - train: [8.830728006614663e-07]
  - val: [1.4384726227945066e-06]
- **mean_shannon_entropy**:
  - train: [1.2364577054977417]
  - val: [1.6011883020401]
- **mean_norm_shannon_entropy**:
  - train: [0.9953052997589111]
  - val: [0.9948742389678955]
- **mean_purity**:
  - train: [1.0]
  - val: [1.0]
- **mean_coherence_l1**:
  - train: [2.489060640335083]
  - val: [3.979365587234497]
- **mean_strength**:
  - train: [0.11578433215618134]
  - val: [0.11548443138599396]
- **mean_born**:
  - train: [0.9969986081123352]
  - val: [0.9983041286468506]
- **order_gap**:
  - train: [0.0009247679263353348]
  - val: [0.00018342584371566772]
- **order_leak**:
  - train: [0.00031745992600917816]
  - val: [3.0077993869781494e-05]

### commutative

- **final_kl_floored**:
  - train: [0.026737360283732414]
  - val: [0.029317470267415047]
- **final_kl_raw**:
  - train: [0.026741698384284973]
  - val: [0.02931082248687744]
- **mean_kl_floored**:
  - train: [0.04202188178896904]
  - val: [0.049551211297512054]
- **mean_kl_raw**:
  - train: [0.042023319751024246]
  - val: [0.049541886895895004]
- **argmax_acc**:
  - train: [0.4166666567325592]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.0009223067318089306]
  - val: [0.0004756872949656099]
- **mean_vn_entropy**:
  - train: [1.2267265319824219]
  - val: [1.58406400680542]
- **mean_shannon_entropy**:
  - train: [1.2267265319824219]
  - val: [1.58406400680542]
- **mean_norm_shannon_entropy**:
  - train: [0.9876775741577148]
  - val: [0.9842342734336853]
- **mean_purity**:
  - train: [0.30050399899482727]
  - val: [0.2100529670715332]
- **mean_coherence_l1**:
  - train: [4.967053879312289e-09]
  - val: [0.0]
- **mean_strength**:
  - train: [0.01633073017001152]
  - val: [0.014147786423563957]
- **mean_born**:
  - train: [0.9544040560722351]
  - val: [0.9719205498695374]
- **order_gap**:
  - train: [3.725290298461914e-08]
  - val: [2.9802322387695312e-08]
- **order_leak**:
  - train: [3.5390257835388184e-08]
  - val: [4.470348358154297e-08]

### ablation_low_strength

- **final_kl_floored**:
  - train: [0.02194262482225895]
  - val: [0.044775303453207016]
- **final_kl_raw**:
  - train: [0.021944470703601837]
  - val: [0.044779222458601]
- **mean_kl_floored**:
  - train: [0.03972354903817177]
  - val: [0.05752449110150337]
- **mean_kl_raw**:
  - train: [0.03972366079688072]
  - val: [0.0575205460190773]
- **argmax_acc**:
  - train: [0.3333333432674408]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.004089008551090956]
  - val: [0.006925657391548157]
- **mean_vn_entropy**:
  - train: [1.2195203304290771]
  - val: [1.572283387184143]
- **mean_shannon_entropy**:
  - train: [1.2282594442367554]
  - val: [1.5797117948532104]
- **mean_norm_shannon_entropy**:
  - train: [0.9887168407440186]
  - val: [0.9815300107002258]
- **mean_purity**:
  - train: [0.30499720573425293]
  - val: [0.21526950597763062]
- **mean_coherence_l1**:
  - train: [0.19781406223773956]
  - val: [0.17170362174510956]
- **mean_strength**:
  - train: [0.02993776649236679]
  - val: [0.034287866204977036]
- **mean_born**:
  - train: [0.9592862725257874]
  - val: [0.947801947593689]
- **order_gap**:
  - train: [7.966533303260803e-06]
  - val: [2.276897430419922e-05]
- **order_leak**:
  - train: [8.95373523235321e-06]
  - val: [4.909932613372803e-06]

### ablation_no_coherence

- **final_kl_floored**:
  - train: [0.028801193460822105]
  - val: [0.02518998086452484]
- **final_kl_raw**:
  - train: [0.028804859146475792]
  - val: [0.025182418525218964]
- **mean_kl_floored**:
  - train: [0.042378898710012436]
  - val: [0.04757636785507202]
- **mean_kl_raw**:
  - train: [0.04237934947013855]
  - val: [0.047566913068294525]
- **argmax_acc**:
  - train: [0.5]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.014438382349908352]
  - val: [0.009111498482525349]
- **mean_vn_entropy**:
  - train: [0.6856346130371094]
  - val: [1.3206839561462402]
- **mean_shannon_entropy**:
  - train: [1.23381507396698]
  - val: [1.5791748762130737]
- **mean_norm_shannon_entropy**:
  - train: [0.9934445023536682]
  - val: [0.981196403503418]
- **mean_purity**:
  - train: [0.6537036299705505]
  - val: [0.3453414738178253]
- **mean_coherence_l1**:
  - train: [1.75943124294281]
  - val: [1.603185772895813]
- **mean_strength**:
  - train: [0.19645793735980988]
  - val: [0.13811983168125153]
- **mean_born**:
  - train: [0.8224562406539917]
  - val: [0.8261658549308777]
- **order_gap**:
  - train: [0.002892153337597847]
  - val: [0.0002610534429550171]
- **order_leak**:
  - train: [0.0006260257214307785]
  - val: [0.0002681463956832886]


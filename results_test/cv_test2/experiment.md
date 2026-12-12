# Reflective Reasoner - Generalization Experiment Results

**Data:** data/all.jsonl  
**CV Method:** split  
**Epochs:** 1  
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
| quantum | 0.0381 +/- 0.0000 [nan, nan] | 0.0380 +/- 0.0000 [nan, nan] | 0.0554 +/- 0.0000 [nan, nan] | 0.0554 +/- 0.0000 [nan, nan] | 0.3333 +/- 0.0000 [nan, nan] | 0.0073 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 1.6007 +/- 0.0000 [nan, nan] | 0.9946 +/- 0.0000 [nan, nan] | 1.0000 +/- 0.0000 [nan, nan] | 3.9782 +/- 0.0000 [nan, nan] | 0.0861 +/- 0.0000 [nan, nan] | 0.9978 +/- 0.0000 [nan, nan] | 0.0001 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| commutative | 0.0308 +/- 0.0000 [nan, nan] | 0.0308 +/- 0.0000 [nan, nan] | 0.0501 +/- 0.0000 [nan, nan] | 0.0501 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0045 +/- 0.0000 [nan, nan] | 1.5748 +/- 0.0000 [nan, nan] | 1.5748 +/- 0.0000 [nan, nan] | 0.9785 +/- 0.0000 [nan, nan] | 0.2137 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0434 +/- 0.0000 [nan, nan] | 0.9169 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_low_strength | 0.0300 +/- 0.0000 [nan, nan] | 0.0300 +/- 0.0000 [nan, nan] | 0.0499 +/- 0.0000 [nan, nan] | 0.0499 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0007 +/- 0.0000 [nan, nan] | 1.5821 +/- 0.0000 [nan, nan] | 1.5835 +/- 0.0000 [nan, nan] | 0.9839 +/- 0.0000 [nan, nan] | 0.2109 +/- 0.0000 [nan, nan] | 0.1058 +/- 0.0000 [nan, nan] | 0.0128 +/- 0.0000 [nan, nan] | 0.9799 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_no_coherence | 0.0296 +/- 0.0000 [nan, nan] | 0.0295 +/- 0.0000 [nan, nan] | 0.0496 +/- 0.0000 [nan, nan] | 0.0496 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0029 +/- 0.0000 [nan, nan] | 1.4188 +/- 0.0000 [nan, nan] | 1.5852 +/- 0.0000 [nan, nan] | 0.9849 +/- 0.0000 [nan, nan] | 0.2922 +/- 0.0000 [nan, nan] | 1.2735 +/- 0.0000 [nan, nan] | 0.1135 +/- 0.0000 [nan, nan] | 0.8492 +/- 0.0000 [nan, nan] | 0.0001 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| do_nothing | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Summary: Training Metrics (for overfitting check)

| Variant | Final KL Floored (lower better) | Final KL Raw (lower better) | Mean KL Floored (lower better) | Mean KL Raw (lower better) | Argmax Acc (higher better) | Neutral TV (lower better) | Mean VN Entropy (higher better) | Mean Shannon Entropy (higher better) | Mean Norm Shannon Entropy (higher better) | Mean Purity (lower better) | Mean Coherence L1 (lower better) | Mean Strength | Mean Born | Order Gap (higher better) | Order Leak (lower better) |
|---------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|
| quantum | 0.0297 +/- 0.0000 [nan, nan] | 0.0297 +/- 0.0000 [nan, nan] | 0.0431 +/- 0.0000 [nan, nan] | 0.0431 +/- 0.0000 [nan, nan] | 0.2500 +/- 0.0000 [nan, nan] | 0.0041 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 1.2341 +/- 0.0000 [nan, nan] | 0.9935 +/- 0.0000 [nan, nan] | 1.0000 +/- 0.0000 [nan, nan] | 2.4847 +/- 0.0000 [nan, nan] | 0.0858 +/- 0.0000 [nan, nan] | 0.9987 +/- 0.0000 [nan, nan] | 0.0001 +/- 0.0000 [nan, nan] | 0.0001 +/- 0.0000 [nan, nan] |
| commutative | 0.0255 +/- 0.0000 [nan, nan] | 0.0256 +/- 0.0000 [nan, nan] | 0.0423 +/- 0.0000 [nan, nan] | 0.0423 +/- 0.0000 [nan, nan] | 0.4167 +/- 0.0000 [nan, nan] | 0.0085 +/- 0.0000 [nan, nan] | 1.2236 +/- 0.0000 [nan, nan] | 1.2236 +/- 0.0000 [nan, nan] | 0.9854 +/- 0.0000 [nan, nan] | 0.3022 +/- 0.0000 [nan, nan] | -0.0000 +/- 0.0000 [nan, nan] | 0.0319 +/- 0.0000 [nan, nan] | 0.9116 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_low_strength | 0.0258 +/- 0.0000 [nan, nan] | 0.0258 +/- 0.0000 [nan, nan] | 0.0420 +/- 0.0000 [nan, nan] | 0.0420 +/- 0.0000 [nan, nan] | 0.4167 +/- 0.0000 [nan, nan] | 0.0028 +/- 0.0000 [nan, nan] | 1.2199 +/- 0.0000 [nan, nan] | 1.2248 +/- 0.0000 [nan, nan] | 0.9864 +/- 0.0000 [nan, nan] | 0.3043 +/- 0.0000 [nan, nan] | 0.1301 +/- 0.0000 [nan, nan] | 0.0184 +/- 0.0000 [nan, nan] | 0.9748 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| ablation_no_coherence | 0.0235 +/- 0.0000 [nan, nan] | 0.0235 +/- 0.0000 [nan, nan] | 0.0397 +/- 0.0000 [nan, nan] | 0.0397 +/- 0.0000 [nan, nan] | 0.5833 +/- 0.0000 [nan, nan] | 0.0073 +/- 0.0000 [nan, nan] | 1.0455 +/- 0.0000 [nan, nan] | 1.2285 +/- 0.0000 [nan, nan] | 0.9888 +/- 0.0000 [nan, nan] | 0.4194 +/- 0.0000 [nan, nan] | 1.0016 +/- 0.0000 [nan, nan] | 0.1116 +/- 0.0000 [nan, nan] | 0.8748 +/- 0.0000 [nan, nan] | 0.0001 +/- 0.0000 [nan, nan] | 0.0000 +/- 0.0000 [nan, nan] |
| do_nothing | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | 0.0307 +/- 0.0072 [0.0261, 0.0354] | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## Paired Comparison: Quantum - Commutative (per fold, held-out)

| Metric | Mean Diff | Std Diff | 95% CI Lower | 95% CI Upper | Per-Fold Diffs |
|--------|-----------|----------|--------------|--------------|----------------|
| final_kl_floored | 0.0072 | 0.0000 | nan | nan | [0.0072] |
| final_kl_raw | 0.0072 | 0.0000 | nan | nan | [0.0072] |
| argmax_acc | 0.3333 | 0.0000 | nan | nan | [0.3333] |
| order_gap | 0.0001 | 0.0000 | nan | nan | [0.0001] |
| mean_vn_entropy | -1.5748 | 0.0000 | nan | nan | [-1.5748] |
| mean_shannon_entropy | 0.0259 | 0.0000 | nan | nan | [0.0259] |
| mean_purity | 0.7863 | 0.0000 | nan | nan | [0.7863] |
| mean_coherence_l1 | 3.9782 | 0.0000 | nan | nan | [3.9782] |

## Raw Data (per fold)

### quantum

- **final_kl_floored**:
  - train: [0.029672300443053246]
  - val: [0.038059163838624954]
- **final_kl_raw**:
  - train: [0.029675083234906197]
  - val: [0.038049232214689255]
- **mean_kl_floored**:
  - train: [0.04312271624803543]
  - val: [0.055440373718738556]
- **mean_kl_raw**:
  - train: [0.04312271624803543]
  - val: [0.05542881414294243]
- **argmax_acc**:
  - train: [0.25]
  - val: [0.3333333432674408]
- **neutral_tv**:
  - train: [0.004075136035680771]
  - val: [0.007282102946192026]
- **mean_vn_entropy**:
  - train: [1.1679981071210932e-06]
  - val: [2.3329389478021767e-06]
- **mean_shannon_entropy**:
  - train: [1.2341389656066895]
  - val: [1.6007214784622192]
- **mean_norm_shannon_entropy**:
  - train: [0.9934930801391602]
  - val: [0.9945842623710632]
- **mean_purity**:
  - train: [1.0]
  - val: [1.0]
- **mean_coherence_l1**:
  - train: [2.4846646785736084]
  - val: [3.9781901836395264]
- **mean_strength**:
  - train: [0.08584452420473099]
  - val: [0.08614026755094528]
- **mean_born**:
  - train: [0.9987139701843262]
  - val: [0.9977752566337585]
- **order_gap**:
  - train: [0.00011100620031356812]
  - val: [6.801635026931763e-05]
- **order_leak**:
  - train: [5.0123780965805054e-05]
  - val: [4.6759843826293945e-05]

### commutative

- **final_kl_floored**:
  - train: [0.025547722354531288]
  - val: [0.03082113154232502]
- **final_kl_raw**:
  - train: [0.02555290423333645]
  - val: [0.030819594860076904]
- **mean_kl_floored**:
  - train: [0.04230744391679764]
  - val: [0.05006430298089981]
- **mean_kl_raw**:
  - train: [0.04230935499072075]
  - val: [0.05005767196416855]
- **argmax_acc**:
  - train: [0.4166666567325592]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.00846290122717619]
  - val: [0.004538545850664377]
- **mean_vn_entropy**:
  - train: [1.223607063293457]
  - val: [1.574841022491455]
- **mean_shannon_entropy**:
  - train: [1.223607063293457]
  - val: [1.574841022491455]
- **mean_norm_shannon_entropy**:
  - train: [0.9854032397270203]
  - val: [0.9785037040710449]
- **mean_purity**:
  - train: [0.3022414743900299]
  - val: [0.21371965110301971]
- **mean_coherence_l1**:
  - train: [-1.4901161193847656e-08]
  - val: [0.0]
- **mean_strength**:
  - train: [0.03190912306308746]
  - val: [0.0433628186583519]
- **mean_born**:
  - train: [0.9115984439849854]
  - val: [0.9169036746025085]
- **order_gap**:
  - train: [2.7939677238464355e-08]
  - val: [5.960464477539063e-08]
- **order_leak**:
  - train: [2.60770320892334e-08]
  - val: [3.725290298461914e-08]

### ablation_low_strength

- **final_kl_floored**:
  - train: [0.025814468041062355]
  - val: [0.03004715032875538]
- **final_kl_raw**:
  - train: [0.025819242000579834]
  - val: [0.03004123829305172]
- **mean_kl_floored**:
  - train: [0.04197822883725166]
  - val: [0.04989238455891609]
- **mean_kl_raw**:
  - train: [0.04198009893298149]
  - val: [0.049883417785167694]
- **argmax_acc**:
  - train: [0.4166666567325592]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.002756946487352252]
  - val: [0.0006869956851005554]
- **mean_vn_entropy**:
  - train: [1.219936490058899]
  - val: [1.5821151733398438]
- **mean_shannon_entropy**:
  - train: [1.2247639894485474]
  - val: [1.5835294723510742]
- **mean_norm_shannon_entropy**:
  - train: [0.986373245716095]
  - val: [0.9839021563529968]
- **mean_purity**:
  - train: [0.30434563755989075]
  - val: [0.2108580470085144]
- **mean_coherence_l1**:
  - train: [0.13012410700321198]
  - val: [0.10577716678380966]
- **mean_strength**:
  - train: [0.018424395471811295]
  - val: [0.012846888974308968]
- **mean_born**:
  - train: [0.9748104214668274]
  - val: [0.979921281337738]
- **order_gap**:
  - train: [4.196539521217346e-06]
  - val: [7.450580596923828e-08]
- **order_leak**:
  - train: [1.339241862297058e-06]
  - val: [9.685754776000977e-08]

### ablation_no_coherence

- **final_kl_floored**:
  - train: [0.02348586730659008]
  - val: [0.029552871361374855]
- **final_kl_raw**:
  - train: [0.02348828874528408]
  - val: [0.02954545058310032]
- **mean_kl_floored**:
  - train: [0.03970780968666077]
  - val: [0.04961780458688736]
- **mean_kl_raw**:
  - train: [0.03970787674188614]
  - val: [0.04960830882191658]
- **argmax_acc**:
  - train: [0.5833333134651184]
  - val: [0.0]
- **neutral_tv**:
  - train: [0.007342422381043434]
  - val: [0.0028567712288349867]
- **mean_vn_entropy**:
  - train: [1.0454907417297363]
  - val: [1.4187575578689575]
- **mean_shannon_entropy**:
  - train: [1.2284554243087769]
  - val: [1.5851584672927856]
- **mean_norm_shannon_entropy**:
  - train: [0.9887580275535583]
  - val: [0.9849143028259277]
- **mean_purity**:
  - train: [0.4193684756755829]
  - val: [0.2922270596027374]
- **mean_coherence_l1**:
  - train: [1.0016131401062012]
  - val: [1.273474931716919]
- **mean_strength**:
  - train: [0.11160144209861755]
  - val: [0.11351297050714493]
- **mean_born**:
  - train: [0.8747982978820801]
  - val: [0.8492062091827393]
- **order_gap**:
  - train: [9.53376293182373e-05]
  - val: [5.282461643218994e-05]
- **order_leak**:
  - train: [3.324449062347412e-05]
  - val: [2.3290514945983887e-05]


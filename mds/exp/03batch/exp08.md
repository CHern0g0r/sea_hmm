# Experiment 8 — Estimator coupling and compute order

**Martin suite `exp8-v1` · completed 13 December 2026 at 18:38 Muscat time**

**Epoch 1 passed the 5% validation bound-violation rule in all 48 comparisons. It could still give a poor estimate of finite-horizon gain.** At $k=8$, the 100k-example Mess3 LSTM ensemble initially missed 92% of the mean oracle gain. More training sharply reduced its error. Static CpG was different: all settings passed the violation rule, but the high-data LSTM predicted essentially zero gain even at epoch 50. Ensemble marginalization guaranteed a smaller gain than averaging within-member gains, with mixed effects on accuracy.

## Setup

Anchored Mess3 used a 32-token prefix, an anchor two steps after the last prefix observation, and the experiment 7 uniform 0–32 training-lookahead recipe. Static CpG used the three-component `b2-cpg` catalog candidate, a 16-token prefix, a uniform 0–8 training lookahead, and a three-class target head with probabilities 0.85, 0.075, and 0.075. Both LSTM and Transformer used three members. The nested training sizes were 200, 500, 1k, 5k, 20k, and 100k. The size sweep used each member's minimum-validation-NLL weights. At 100k the fixed-epoch sweep also evaluated epochs 1, 2, 5, 10, 25, and 50. Mess3 reused 24 compatible experiment 7 member artifacts. The remaining 48 members were trained for this run. [Design](03batch_exp_09_12.md) · [Suite implementation](../../../src/sea_hmm/experiments/exp8.py)

Validation and test each contained 1,024 prefixes per process. All settings within a process and split used the same 128 HMM continuations per prefix, sampled at length 8 and truncated to $k\in\{1,2,4,8\}$. The single estimator used member 0. $L^{(1)}$ averaged the within-member gains, and $L^{(2)}$ computed gain after averaging member predictions at each continuation. All three centered their predictions using the continuation average. Direct-prefix BALD and both oracle excess risks used the model predictions at the unextended prefix.

## Oracle reference

The finite-horizon reference averages the KL divergence from the continued oracle target posterior to the exact prefix target posterior. The matched reference instead centers the oracle with its own continuation average, using the same draws as the learned estimators. The Monte Carlo SE below measures suffix sampling variability in the mean at $k=8$, conditional on the test prefixes. The across-prefix SE measures variation in the sampled gain across those prefixes.

| Test process | Exact mean $R_{\mathrm{spec}}$ | Oracle gain, $k=1$ | $k=2$ | $k=4$ | $k=8$ | Matched gain, $k=8$ | MC SE / across-prefix SE, $k=8$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anchored Mess3 | 0.280598 | 0.068720 | 0.166511 | 0.214808 | 0.218075 | 0.215868 | 0.000756 / 0.002157 |
| Static CpG | 0.570486 | 0.000142 | 0.000303 | 0.000642 | 0.001347 | 0.001336 | 0.000015 / 0.000096 |

Values are in nats. At $k=8$, the gains recovered 77.7% of mean specification uncertainty in Mess3 and 0.24% in CpG. The CpG validation gain was 0.001065 nats, close to the design pilot's 0.00105. The gap between the test oracle and the oracle specification bound explains why a zero or severely attenuated estimate can pass the violation check, particularly on CpG.

## High-data accuracy at the validation-selected weights

| Process | Architecture | Mean \(L^{(2)}\) | Gain MAE | Matched-gain MAE | MAE vs. \(R_{\mathrm{spec}}\) | BALD | Member KL | Ensemble KL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Anchored Mess3 | LSTM | 220.746 | 4.692 | 5.503 | 60.052 | 0.400 | 6.188 | 5.760 |
| Anchored Mess3 | Transformer | 218.321 | 5.290 | 5.418 | 62.427 | 4.996 | 7.795 | 2.696 |
| Static CpG | LSTM | 0.000 | 1.347 | 1.336 | 570.486 | 0.007 | 1.475 | 1.469 |
| Static CpG | Transformer | 0.010 | 1.337 | 1.326 | 570.476 | 0.099 | 1.770 | 1.671 |

Test results at \(N=100000,\ k=8\), in millinats. The matched and finite-horizon MAEs lead to the same qualitative comparison. The larger errors against full specification include the information still unavailable at this horizon. Both CpG models fell close to the zero-gain baseline, whose test MAE is 1.347 millinats.

## H8.1 · Ordering and estimator coupling

All 393,216 paired prefix–horizon scores across validation and test satisfied $L^{(1)}-L^{(2)}\geq-10^{-10}$ nats. The minimum was $-6.66\times10^{-16}$ nats, at floating-point precision. This verifies the ordering implied by the shared-draw predictive joint.

At $k=8$, across the six fixed checkpoint means on test, the gap–BALD Pearson/Spearman correlations were 0.676/0.829 for Mess3 LSTM and 0.533/0.829 for Mess3 Transformer. CpG LSTM gave 0.229/0.383 with gaps at numerical precision in several settings. CpG Transformer gave −0.204/−0.314. Within the validation-selected 100k Mess3 settings, the corresponding test-prefix correlations were only 0.234/0.182 and 0.183/0.104. Checkpoint-level association was stronger than prefix-level association in that benchmark.

From $N=200$ to 100k, the test mean gap at $k=8$ shrank from 2.110 to 0.219 millinats for Mess3 LSTM, 8.893 to 1.461 for Mess3 Transformer, and 0.326 to 0.010 for CpG Transformer. CpG LSTM's endpoint gap was at floating-point precision. The trends were nonmonotonic. Mess3 LSTM reached 25.360 millinats at $N=5000$. **The ordering held exactly to tolerance. The association with BALD and the reduction with (N) depended on the benchmark and setting.**

## H8.2 · When training improves gain estimation

The order rule considered each process, architecture, horizon, and estimator separately. All 48 comparisons chose epoch 1, at 2,346 optimizer steps summed over the three members. All 48 also met the 5% target on the full test cohort at that epoch. There were therefore no earlier eligible comparisons in the output of the order rule. Comparing epoch 1 with epoch 50 shows what the rule missed.

| Process | Architecture | Epoch 1 $L^{(2)}$ MAE | Epoch 50 $L^{(2)}$ MAE | Change [paired 95% interval] |
|---|---|---:|---:|---:|
| Anchored Mess3 | LSTM | 201.095 | 5.263 | −195.831 [−200.000, −191.824] |
| Anchored Mess3 | Transformer | 16.123 | 4.843 | −11.279 [−12.027, −10.536] |
| Static CpG | LSTM | 1.347 | 1.347 | No change at reported precision |
| Static CpG | Transformer | 1.337 | 1.100 | −0.237 [−0.290, −0.189] |

All entries are test MAE in millinats at $N=100000, k=8$. Epoch 50 used 117,300 cumulative optimizer steps across the ensemble, 114,954 more than epoch 1. Intervals use 5,000 paired test-prefix bootstrap draws and describe the fixed fitted members and oracle draws.

![Mess3 test ensemble-marginal gain MAE across epochs](figures/exp08-anchored_mess3-checkpoint-mae.svg)

![Static CpG test ensemble-marginal gain MAE across epochs](figures/exp08-static_cpg-checkpoint-mae.svg)

At $k=8$, all high-data epoch-1 mean gains were biased downward. Later Mess3 checkpoints could overshoot. At LSTM epoch 10, the single-model mean gain was 0.24964 nats against the 0.21808-nat oracle, and it exceeded the specification bound on 12.30% of test prefixes. The within-member and marginal estimators reduced that rate to 1.86% and 1.56%. The error was also visible against the matched oracle, where their MAEs were 0.03377, 0.01056, and 0.00828 nats respectively.

Lower prefix BALD alone did not identify the best checkpoint. At $k=8$ the Mess3 Transformer had lower BALD at epoch 50 than at epoch 25 (0.383 versus 1.557 millinats), while marginal gain MAE increased from 4.457 to 4.843 millinats. CpG Transformer's epoch-50 marginal estimator improved over epoch 1, but still recovered only 25.7% of the mean oracle gain. CpG LSTM at 100k had essentially zero gain at every fixed checkpoint. Its direct-prefix mean member KL at epoch 50 remained 1.449 millinats even as BALD was near zero. The experiment supports waiting for better fitted predictors on Mess3 when quantitative gain accuracy matters. It provides no general BALD cutoff for beginning specification estimation.

### Uncertainty components across training epochs

Each figure shows test means over 1,024 prefixes at six checkpoints of the same training run ($N=100{,}000$). Epochs use a logarithmic scale. The first two figures use [Experiment 7](exp07.md) checkpoints ($M=20$, $k=32$), which include the learned residual estimates. Static CpG uses Experiment 8 ($M=3$, $k=8$). Compare trends within each process since the ensemble sizes and horizons differ. [Checkpoint data in nats](csv/exp08-checkpoint-components.csv)

* **Specification.** The solid lines show mean within-member gain $L^{(1)}$. The dashed line shows full oracle $R_{\mathrm{spec}}$ and the dotted line shows oracle gain at horizon $k$.
* **Residual.** The solid lines show mean member entropy after observing the suffix. The dashed line shows oracle $R_{\mathrm{res}}$. The dotted line estimates the entropy remaining after $k$ observations as $R_{\mathrm{res}}+R_{\mathrm{spec}}-L_{\mathrm{oracle}}(k)$, including unresolved specification uncertainty.
* **Epistemic.** Solid lines show direct-prefix BALD in millinats. Each architecture has its own dashed oracle curve because mean member KL depends on the fitted predictors and changes during training.

![Anchored Mess3 specification, residual and epistemic uncertainty by epoch against oracle references](figures/exp08-anchored_mess3-components.svg)

**Anchored Mess3.** The LSTM's mean gain rose from 0.118 to 0.212 nats between epochs 1 and 2. By epoch 50 both architectures were close to the 32-token oracle gain of 0.219 nats. The gap to full specification uncertainty (0.281 nats) remained.

![Static Gaussian switching specification, residual and epistemic uncertainty by epoch against oracle references](figures/exp08-static_gaussian_mean_separated-components.svg)

**Static Gaussian switching.** As training progressed, the gain and residual estimates approached their finite-horizon references. At epoch 50 both residual estimates were near 0.62 nats, about 0.09 nats above the oracle residual. This difference closely matches the specification uncertainty still unresolved after 32 observations.

<!-- ![Static CpG specification with a magnified gain inset, residual oracle references and epistemic uncertainty by epoch](figures/exp08-static_cpg-components.svg)

**Static CpG.** The inset shows the gain in millinats. At epoch 50 the Transformer reached 0.718 millinats of the 1.347-millinat oracle gain, while the LSTM remained near zero. These are within-member gains. The earlier checkpoint plots evaluate $L^{(2)}$ after averaging member predictions. The residual panel shows only the two oracle references because Experiment 8 did not retain the mean continuation entropy of the fitted members. -->

## H8.3 · Ensemble smoothing in the intermediate BALD regime

The intermediate regime uses the middle validation BALD tercile within each setting, with the validation cut points applied to test. The table gives equal weight to each nonempty test setting. Empty intermediate bins, including bins created by tied BALD values, were excluded.

| Process | Estimator | Nonempty settings | Mean violation rate | Mean gain MAE (millinats) |
|---|---|---:|---:|---:|
| Anchored Mess3 | Single | 96 | 0.775% | 53.596 |
| Anchored Mess3 | $L^{(1)}$ | 96 | 0.388% | 49.574 |
| Anchored Mess3 | $L^{(2)}$ | 96 | 0.320% | 50.935 |
| Static CpG | Single | 72 | 0% | 0.545 |
| Static CpG | $L^{(1)}$ | 72 | 0% | 0.534 |
| Static CpG | $L^{(2)}$ | 72 | 0% | 0.523 |

Marginalization reduced mean violations relative to both alternatives in Mess3, while $L^{(1)}$ had the lowest mean MAE there. $L^{(2)}$ had strictly lower MAE than both alternatives in 17 of 96 Mess3 settings and 14 of 72 CpG settings. On CpG all three methods had zero violations across every split and setting. **The joint hypothesis of lower violations and lower MAE than both alternatives was unsupported.**

At 100k and $k=8$, the validation-selected Mess3 Transformer was a clear case where marginalization helped accuracy: $L^{(2)}$ reduced test MAE by 5.579 millinats versus the single model [5.054, 6.119] and by 0.275 versus $L^{(1)}$ [0.183, 0.367], using the same paired-prefix bootstrap. In the corresponding LSTM cell, $L^{(2)}$ improved on $L^{(1)}$ by 0.075 millinats [0.062, 0.088] but had 0.522 millinats more MAE than the single model [0.424, 0.624].

## Validation-selected BALD thresholds

For each setting and estimator, the threshold accepted the largest validation prefix set attainable with a BALD cutoff and at most 5% bound violations. No validation setting required zero coverage. On Mess3, 8 of 288 unfiltered validation settings and 7 of 288 unfiltered test settings exceeded 5%. Applying the validation cutoffs reduced the test count above 5% to 6 of 288. Some failures involved substantial loss of coverage. At Mess3 LSTM epoch 10 and $k=8$, the cutoff for the single estimator accepted just 5 of 1,024 test prefixes, with one violation. For CpG every validation setting accepted the full cohort, test coverage was at least 99.61%, and violations were zero. The cutoff controlled a one-sided validation event and performed weakly as a general test reliability screen.

## Run provenance

Preparation `111600`, training `111601`, scoring `111602`, and reporting `111603` all exited with code 0. The production suite recorded 48 ensemble weight settings, 384 split-by-horizon evaluations, and 1,152 estimator summary rows. Code commit `a376c50` and scripts commit `38613c6` were synchronized to Martin. The run took about 39 minutes from submission, including 14 min 47 s for the training array and 23 min 38 s for the scoring array.

Canonical tables and phase diagrams are under `/shared/home/fedor.chernogorskii/agent/art/sea_hmm/sea-hmm-exp8/suites/exp8-v1`. The analyses above use `oracle.csv`, `metrics.csv`, `phase.csv`, `correlations.csv`, `thresholds.csv`, `order.csv`, and `per_prefix.csv`. There was one nested training cohort and one three-member ensemble per condition. The intervals capture held-out prefix variability conditional on those runs. [Experiment 7 report](exp07.md)

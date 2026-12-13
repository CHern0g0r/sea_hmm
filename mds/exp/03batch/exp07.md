# Experiment 7 — Independent uncertainty controls and estimator priority

**Martin suite `exp7-m20-v1` · Completed 13 December 2026 at 15:23 Muscat time**  
Training array `110465` · GPU scoring array `110469` · Report job `110470`

**Increase training data first for Anchored Mess3. Increase suffix length first for static Gaussian switching.** Both architectures agreed under the equal-weight mean absolute error (MAE) objective. At a 32-observation suffix, increasing the training cohort from 200 to 100,000 improved all three component estimates in all four benchmark–architecture pairs. At a one-observation suffix, the effects on residual and specification error were mixed. The exact control checks passed, and all 24 off-diagonal learned sensitivity ratios stayed below 0.05 on both validation and test.

## Setup and measurements

Anchored Mess3 used a 32-observation prefix and a target anchored two transitions after the last prefix observation. The mean-separated static Gaussian benchmark used an eight-observation prefix and the mixture component as intent. Each of 68 conditions trained 20 LSTM or Transformer members for 50 epochs with one uniformly sampled lookahead per training episode per epoch. The primary models used each member's minimum-validation-NLL checkpoint. The fixed-data checkpoint analysis evaluated epochs 1, 2, 5, 10, 25, and 50 from the same 100,000-episode runs. Each split contained 1,024 held-out prefixes. The three controls and the complete sweep grids are given in the [design](03batch_exp_09_12.md) and [oracle proof](independent_controls_proof.md).

For each prefix $x$, the oracle quantities were residual entropy $R_{\mathrm{res}}(x)$, specification uncertainty $R_{\mathrm{spec}}(x)$, and average member excess risk $\bar R_{\mathrm{exc}}(x)=M^{-1}\sum_m D_{\mathrm{KL}}(p_x\Vert q_m)$. Ensemble excess risk is $D_{\mathrm{KL}}(p_x\Vert\bar q)$. The epistemic estimate used direct-prefix BALD, $H(\bar q)-M^{-1}\sum_m H(q_m)$. The residual estimate was mean member entropy after conditioning on sampled continuations. The specification estimate was the mean within-member information gain from those continuations. The 128 draws were sampled at $k=32$ and truncated to the same shorter horizons $k\in\{1,2,4,8,16,32\}$. Within the training-size sweep, nested training cohorts shared validation and test prefixes, continuations, and member seeds. Each observation channel was scored on prefixes drawn from that channel. [Scoring implementation](../../../src/sea_hmm/experiments/exp7_scores.py)

The full-oracle MAE measures error against the three oracle quantities. Finite-horizon diagnostics use the oracle expected target entropy after $k$ observations and the oracle clarification gain $L_{\mathrm{oracle}}(x;k)$. The matched specification reference applies the learned estimator's centering rule to oracle probabilities on the same continuation draws. The gap to the full oracle measures unresolved specification at that horizon. Signed errors are estimate minus oracle. Numbers below use the test split unless specified.

## Hypothesis verdicts

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H7.1 · Class splitting isolates residual uncertainty | **Confirmed** | Binary and uniform splits produced the analytical entropy increments and preserved specification pointwise. The factorized predictor preserved both excess risks. Temperature moved both oracle terms. |
| H7.2 · Increasing overlap raises specification uncertainty at fixed residual entropy | **Confirmed** | Both channel sweeps were monotone in mean oracle specification and held residual entropy fixed. The largest high-data member excess risk across either grid was 0.01457 nats. All four learned channel sweeps met the isolation threshold. |
| H7.3 · Increasing $N$ lowers oracle excess risk | **Supported across endpoints** | Both excess risks fell from 200 to 100k in all four pairs, with exact invariance of the other oracle terms. Anchored Mess3 LSTM had local reversals. BALD underestimated mean member excess risk throughout the test $N$-grid. |
| H7.4 · Lower epistemic uncertainty improves residual and specification estimates | **Supported at $k=32$, conditional overall** | More data reduced both full-oracle MAEs in every pair at $k=32$. At $k=1$, Gaussian Transformer got worse on both despite better finite-horizon predictor fit. |
| H7.5 · Improving one approximation improves the others | **Partially supported** | Longer suffixes reliably improved full-oracle specification MAE and improved residual MAE in every high-data pair. Direct-prefix epistemic MAE was invariant to $k$ by construction, and finite-horizon predictor error sometimes increased. More data improved all three estimates at $k=32$. |

## Oracle controls and learned coupling

### Residual intervention

Binary splitting increased $R_{\mathrm{res}}$ by $H_b(\rho)$, reaching $+\log 2=0.69315$ nats at $\rho=0.5$. Uniform splitting added $\log m$ for $m\in\{1,2,4,8\}$. $R_{\mathrm{spec}}$ stayed fixed on the shared prefixes. Applying the identical split factor to the fixed predictor preserved average member and ensemble KL, including the zero-probability subclasses at $\rho=0$. For freely trained six-class heads, the largest member-KL span was 0.00193 nats. Across the four pairs, the largest within-pair spans in residual, specification, and epistemic MAE were 0.00895, 0.00466, and 0.00222 nats, respectively. None had a consistent monotone response to $\rho$ across all four pairs.

The coupled temperature reference moved in the opposite directions for the two oracle quantities. From the hard head to uniform, residual entropy rose from zero to $\log 3=1.09861$ nats in both benchmarks. Mean specification fell from 0.72830 to zero in Mess3 and from 0.68074 to zero in Gaussian switching. This rerun used 5,000 prefixes and 256 draws at the configured horizon. [Experiment 1 temperature design](../01batch/exp01.md#target-head-temperature-sweep)

### Specification intervention

| Benchmark | Mean residual across channel | Specification at complete overlap | Specification at strongest tested channel | Largest high-data member KL across channel |
|---|---:|---:|---:|---:|
| Anchored Mess3 | 0.63903 | 0.45958 at $\alpha=1/3$ | 0.23372 at $\alpha=0.98$ | 0.01018 |
| Static Gaussian switching | 0.52668 | 0.57193 at $s=0$ | 0.02523 at $s=3$ | 0.01457 |

At complete overlap the posterior equaled the intent prior, so $R_{\mathrm{spec}}(x)=I(Y;Z)$ for every prefix. For Mess3, perfectly identifying the last visible state would still leave 0.22318 nats of specification uncertainty through the two future transitions. The informative evaluated endpoint retained this floor.

Complete overlap also gives the clearest counterexample to treating the three estimator errors as interchangeable. Prefix prediction is nearly constant and easy to learn, with mean member KL at most 0.00030 nats. The suffix carries no information about intent, so residual and specification full-oracle MAEs are each approximately 0.460 nats for Mess3 and 0.572 nats for Gaussian switching. A more informative channel sharply reduced both errors while often increasing epistemic MAE. From complete overlap to the strongest channel, epistemic MAE rose in all four pairs. Residual MAE across the channel thus changed by up to 0.559 nats while true residual entropy stayed fixed.

### Independence checks

All numeric checks used float64 and a $10^{-10}$-nat tolerance. The largest discrepancy in the 68 analytical oracle rows was $1.67\times 10^{-15}$ nats. The largest factorized-predictor discrepancy was $1.11\times 10^{-15}$ nats, the largest paired oracle-term discrepancy was $6.66\times 10^{-16}$ nats, and the largest cross-entropy decomposition error across the 384 validation and test rows was $1.05\times 10^{-15}$ nats.

The learned sensitivity ratio divides each off-target mean risk span by the intended mean risk span. All residual and specification cross-effects were at floating-point scale or exactly zero. Changing $N$ moved neither oracle term. The two appreciable off-diagonal entries were the changes in member excess risk below.

| Benchmark | Architecture | Residual sweep → member KL | Channel sweep → member KL |
|---|---|---:|---:|
| Anchored Mess3 | LSTM | 0.28% | 4.49% |
| Anchored Mess3 | Transformer | 0.13% | 2.88% |
| Static Gaussian switching | LSTM | 0.21% | 2.64% |
| Static Gaussian switching | Transformer | 0.10% | 0.89% |

The threshold was 5%. The maximum validation ratio was 4.48%. These results support intervention isolation on the tested grids. Statistical independence of the risk values across prefixes was outside this check.

### Oracle risks across the controls

Each row varies one control and each column shows the resulting mean oracle risk in nats. The span above each panel is the maximum minus the minimum across the displayed settings. Residual and specification risks share one curve across architectures because they come from the same oracle on the same prefixes. Average member excess risk uses the fitted predictors, so it has one curve per architecture. Spans below $10^{-10}$ nats display as zero. The horizontal positions give equal space to the tested settings.

![Anchored Mess3 mean oracle residual, specification, and member excess risk across all three controls](figures/exp07-mess3-oracle-controls.png)

*Figure 1. Anchored Mess3 oracle risks. Class splitting increases residual risk by 0.69315 nats across its grid. Increasing emission purity lowers specification risk by 0.22586 nats. Training size leaves both oracle entropy terms fixed while member excess risk falls overall.*

![Static Gaussian mean oracle residual, specification, and member excess risk across all three controls](figures/exp07-gaussian-oracle-controls.png)

*Figure 2. Static Gaussian oracle risks. Increasing separation lowers specification risk by 0.54670 nats at fixed residual risk. The channel also changes LSTM member excess risk by 0.01444 nats across its grid.*

### Estimator error across the controls

![Anchored Mess3 test MAE for all three components under class-split, channel, and training-size sweeps](figures/exp07-mess3-controls.png)

*Figure 3. Anchored Mess3 component errors at $k=32$. The middle row uses emission purity $\alpha$, with larger values giving more informative observations. Each panel has its own vertical scale.*

![Static Gaussian test MAE for all three components under class-split, channel, and training-size sweeps](figures/exp07-gaussian-controls.png)

*Figure 4. Static Gaussian component errors at $k=32$. The middle row uses separation scale $s$, with larger values giving more informative observations. Each panel has its own vertical scale.*

## Training-size and checkpoint effects

Mean member excess risk dropped by **95.1–97.4%** from 200 to 100k examples. The largest Mess3 LSTM improvement occurred between 5k and 25k examples, when member KL fell from 0.14540 to 0.00792 nats. At 1k it had been worse than at 200, and its ensemble KL rose slightly from 25k to 100k, from 0.00521 to 0.00557. The other three pairs had monotone member and ensemble KL on the sampled $N$-grid. BALD was lower at 100k than at 200 in all pairs, but moved nonmonotonically for both Mess3 architectures. Its mean was below average member KL in all 20 primary test cells.

| Benchmark | Architecture | Member KL, 200 → 100k | Ensemble KL, 200 → 100k | BALD, 200 → 100k |
|---|---|---:|---:|---:|
| Anchored Mess3 | LSTM | 0.17326 → 0.00677 | 0.15964 → 0.00557 | 0.01181 → 0.00114 |
| Anchored Mess3 | Transformer | 0.13411 → 0.00657 | 0.07120 → 0.00193 | 0.05827 → 0.00458 |
| Static Gaussian switching | LSTM | 0.08839 → 0.00282 | 0.08013 → 0.00184 | 0.00773 → 0.00098 |
| Static Gaussian switching | Transformer | 0.08773 → 0.00231 | 0.07067 → 0.00082 | 0.01310 → 0.00149 |

At fixed $N=100\mathrm{k}$ and $k=32$, all four pairs also improved both oracle risks and all three component MAEs between epochs 1 and 50. For Mess3 LSTM, residual MAE fell from 0.323 to 0.064 and specification MAE from 0.162 to 0.063. For Gaussian Transformer, the corresponding changes were 0.139 to 0.096 and 0.135 to 0.099. Some intermediate changes reversed direction. For example, Mess3 LSTM specification MAE rose from 0.060 at epoch 10 to 0.063 at epoch 25.

## Estimator coupling across training size and horizon

### More data improves predictor fit at either endpoint horizon

At $k=32$, moving from 200 to 100k examples reduced full-oracle residual MAE by 0.078–0.285 nats, specification MAE by 0.034–0.112, and epistemic MAE by 0.074–0.156. All 12 paired 95% intervals were positive. Residual and specification MAE against the corresponding finite-horizon references also improved in all four pairs at both $k=1$ and $k=32$.

At $k=1$, the reduction in predictor error sometimes exposed a larger horizon gap. The Gaussian Transformer’s residual MAE against the finite-horizon target improved from 0.14684 to 0.01186 nats, while its full-oracle residual MAE increased by **0.11510** [0.10960, 0.12063]. Its matched specification MAE improved from 0.01057 to 0.00147, while full-oracle specification MAE increased by **0.00958** [0.00896, 0.01025]. At that horizon the model had previously offset some of the finite-horizon bias. The short-horizon residual change was inconclusive for Mess3 Transformer and Gaussian LSTM. Only Mess3 LSTM clearly improved both full-oracle residual and specification estimates with more data at $k=1$.

### Longer suffixes close the information gap

Increasing $k$ from 1 to 32 reduced full-oracle specification MAE in all eight low- and high-data pairs. At $N=100\mathrm{k}$, residual MAE fell by 0.135–0.244 nats in all four pairs. At $N=200$, it improved for both Gaussian architectures, showed no clear change for Mess3 LSTM, and increased by **0.01757** [0.01417, 0.02090] for Mess3 Transformer. At $N=200$ the matched specification MAE increased in all four pairs even as full-oracle specification MAE improved. More observations increased the available clarification and also made the predictor's continuation errors more consequential.

Direct-prefix BALD and its oracle reference remain identical when only $k$ changes. Rollout BALD is a separate diagnostic. Its MAE against prefix member KL at $N=100\mathrm{k}$ increased from $k=1$ to $k=32$ in every pair, by 0.00047–0.00145 nats. The component endpoint intervals use 5,000 paired bootstrap resamples of the 1,024 test prefixes. They describe the fixed ensembles and cohorts.

![Test MAE heatmaps across the full training-size by suffix-length grid](figures/exp07-size-by-horizon.png)

*Figure 5. The full $N\times k$ grid shows the interaction. For the direct-prefix epistemic estimate, each row stays flat across $k$. The four endpoint values in each heatmap are in millinats.*

### The remaining error at high data is mostly the finite-horizon gap

| Benchmark | Exact mean specification | Oracle gain at $k=1$ → $k=32$ | Fraction recovered at $k=32$ | Spec. matched MAE at $k=32$, LSTM / Transformer |
|---|---:|---:|---:|---:|
| Anchored Mess3 | 0.28060 | 0.06878 → 0.21923 | 78.1% | 0.00420 / 0.00410 |
| Static Gaussian switching | 0.34960 | 0.01686 → 0.25742 | 73.6% | 0.00617 / 0.01160 |

At $N=100\mathrm{k}$ and $k=32$, residual estimates overestimated $R_{\mathrm{res}}$ by 0.065 nats in Mess3 and 0.101–0.108 in Gaussian switching. Specification estimates underestimated $R_{\mathrm{spec}}$ by 0.062–0.064 and 0.100–0.106 nats, respectively. The respective oracle specification gap MAEs were about 0.061 and 0.092 nats, whereas the matched predictor MAEs in the table were an order of magnitude smaller. Mean gain Monte Carlo standard errors were 0.00076 and 0.00069 nats at $k=32$. Mess3's mean oracle gain was already 0.21920 at $k=8$. Gaussian switching still gained 0.08133 nats from $k=16$ to $k=32$. Longer horizons beyond 32 were outside this run.

![Oracle horizon gap, full-oracle MAE, and matched-horizon predictor error at high data](figures/exp07-finite-horizon.png)

*Figure 6. At $N=100\mathrm{k}$, the oracle horizon gap closely tracks the full-oracle residual and specification errors. The matched-horizon curves measure predictor error on the available observations. The curves are separate MAEs.*

## Which to optimize first

The first-step comparison starts from $N=200,k=1$. It gives equal weight to the three full-oracle MAEs in nats. One move increases $N$ to 100k at $k=1$. The other increases $k$ to 32 at $N=200$. The margin is the data-first reduction minus the suffix-first reduction, with the production report's paired 95% bootstrap interval from 2,000 test-prefix resamples.

| Benchmark | Architecture | Data-first MAE reduction | Suffix-first MAE reduction | Margin [95% interval] | First move |
|---|---|---:|---:|---:|---|
| Anchored Mess3 | LSTM | 0.10895 | 0.03562 | +0.07333 [0.07004, 0.07667] | **More training data** |
| Anchored Mess3 | Transformer | 0.03892 | 0.02249 | +0.01642 [0.01428, 0.01855] | **More training data** |
| Static Gaussian switching | LSTM | 0.02815 | 0.12040 | −0.09225 [−0.09589, −0.08874] | **Longer suffix** |
| Static Gaussian switching | Transformer | −0.01696 | 0.05857 | −0.07553 [−0.07779, −0.07322] | **Longer suffix** |

Validation had the same winner in every cell. For Mess3, the larger first-step gain from short-horizon training came mainly from epistemic MAE. If specification MAE is the sole objective, extending the suffix was the larger first move in all four cells. In Gaussian switching, the suffix recovered enough information to reduce residual and specification MAE together. The second move still improved equal-weight MAE in each pair along its preferred path. With both moves applied, final mean MAE was 0.04449 and 0.04361 for Mess3 LSTM and Transformer, and 0.06765 and 0.07151 for their Gaussian counterparts.

This is an accuracy ranking for fixed endpoint moves. The cost profiles differ. At 100k, cumulative member training took approximately 2.1–5.5 hours per ensemble across the four pairs. Extending the suffix reused the trained weights and increased scored predictor token positions by **1.93×** for Mess3 and **4.42×** for Gaussian switching at the same prefix count and number of draws. The ranking depends on the starting $N,k$, the benchmark, and the relative weights assigned to the errors. The prefix bootstrap captures held-out variability conditional on these trained pools. Variation across independently regenerated cohorts and pools remains unmeasured.

## Run and artifact provenance

All four training tasks, all four scoring tasks, and the report job exited successfully. Martin produced **1,360 member artifacts**, **68 scored conditions**, and **384 validation/test summary rows**. Training took 21 h 54 min, scoring took 2 h 52 min, and report assembly took 59 s. The synchronized code commit was `a5e9236c7fc7e7c439c429c682574471a579acc4` and the cluster scripts commit was `190b6487cf46afc47f0733b96b7256708bf6590b`.

Canonical results are under `/shared/home/fedor.chernogorskii/agent/art/sea_hmm/sea-hmm-exp7/suites/exp7-m20-v1`. The component plots use held-out rows from `metrics.csv`. `per_prefix.csv` supplies the paired endpoint contrasts. `oracle_checks.csv`, `factorized_checks.csv`, `pairing_checks.csv`, and `sensitivity.csv` document the independence checks. The first-step margins, grid, and second-step results are in `priority.csv`, `priority_grid.csv`, and `priority_paths.csv`.

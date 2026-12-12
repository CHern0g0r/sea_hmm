# Uncertainty controls and clarification experiments

## Experiment 7: Independent Controls for $R_{\mathrm{res}}$, $R_{\mathrm{spec}}$, and $R_{\mathrm{exc}}$

Vary one uncertainty component at a time. Class splitting isolates residual uncertainty in the oracle decomposition. Observation overlap changes specification uncertainty at fixed residual entropy. Training size changes the learned predictor at fixed oracle uncertainty. The guarantees and their assumptions are derived in the [independent controls proof](independent_controls_proof.md).

### Processes and construction

* **Anchored Mess3** is the primary discrete benchmark. Start from the [base configuration](../../../cfg/process/base/anchored_mess3.yaml) with prefix length $32$, the anchor two steps after the prefix, and its equal-entropy target rows.
* **Static Gaussian switching** is the continuous benchmark. Use the [three-component mean-separated mixture](../../../cfg/process/base/static_gaussian_mean_separated.yaml) at prefix length $8$. The component is the intent. Each component has two hidden regimes, and the second-coordinate mean identifies the component up to observation noise.

### Control sweeps

| Target | What changes | Exact invariant and learned check |
| --- | --- | --- |
| **Residual $R_{\mathrm{res}}$** | Split each base class $c$ into two subclasses with $p_\rho(c,j\mid z)=p_0(c\mid z)r_\rho(j)$ and $r_\rho=(1-\rho,\rho)$. Sweep $\rho\in\{0,0.1,0.2,0.3,0.4,0.5\}$ at a fixed output dimension $2C$. Hold the HMM, prefixes, and coarse labels fixed. Check uniform $m$-way splits with $m\in\{1,2,4,8\}$ as a separate oracle check. | The split adds exactly $H_b(\rho)$ to $R_{\mathrm{res}}$ and preserves $R_{\mathrm{spec}}$ pointwise. For an exact learned-risk control, take a fixed predictor and set $q_\rho(c,j\mid x)=q_0(c\mid x)r_\rho(j)$ for every member. This also preserves both oracle excess risks. Train a fixed-size $2C$-output ensemble at each $\rho$ to measure any excess-risk change when the split is learned. |
| **Specification $R_{\mathrm{spec}}$** | Hold the target table, prior, transitions, and prefix length fixed. For Mess3, sweep diagonal emission purity $\alpha\in\{1/3,0.40,0.55,0.70,0.85,0.95,0.98\}$ and set the other two entries in each row to $(1-\alpha)/2$. For static Gaussian switching, multiply only the component offsets $(-0.5,0,0.5)$ in the second coordinate by $s\in\{0,0.05,0.25,0.5,1,2,3\}$, with the switching-coordinate means and both variances fixed. | Equal target-row entropies give $R_{\mathrm{res}}(x)=c_0$ for every prefix. Complete overlap makes the observations independent of $Z$, giving $R_{\mathrm{spec}}(x)=I(Y;Z)$. Measure the informative endpoint at the configured context and anchor. In particular, future-anchor state transitions still create uncertainty for Mess3. Measure learned excess risk at each setting. |
| **Epistemic $R_{\mathrm{exc}}$** | Freeze the generator, target table, prefix length, and validation and test prefixes. Vary training size over nested cohorts with $N\in\{200,1\text{k},5\text{k},25\text{k},100\text{k}\}$. Use fixed-$N$ checkpoints as a secondary sweep. | Oracle $R_{\mathrm{res}}(x)$ and $R_{\mathrm{spec}}(x)$ are exactly invariant for every prefix. Track both oracle excess risks and BALD as in [Experiment 5](../02batch/02batch_exp_09_12.md). |

Use $N=100{,}000$ for the learned residual and specification sweeps. Within each sweep, hold architecture, ensemble size, training recipe, and member seeds fixed. The specification sweep evaluates each model on prefixes from its own observation channel. Run the [Experiment 1 temperature sweep](../01batch/exp01.md#target-head-temperature-sweep) as a coupled reference for the class split.

### Hypotheses

* **H7.1.** Class splitting shifts $R_{\mathrm{res}}$ by $H_b(\rho)$, or by $\log m$ for a uniform split, while preserving $R_{\mathrm{spec}}$. Temperature changes both terms.
* **H7.2.** Increasing observation overlap raises mean $R_{\mathrm{spec}}$ at constant $R_{\mathrm{res}}$. Test whether high-data excess risk remains small across the channel sweep.
* **H7.3.** Increasing $N$ reduces average member and ensemble excess risk while both oracle uncertainty terms stay fixed. Measure BALD separately.
* **H7.4.** Lower epistemic uncertainty leads to the better approximation of specification and aleatoric components. Compare the estimation error of different components after the decrease in one of the oracle terms.
* **H7.5.** Improving one of the estimates provides better estimates for other components. Sweep the specification (suffix size) and epistemic (dataset size) approximations quality and check the behaviour of other estimates.

### Validation checks

1. **Exact invariance.** Check the analytical residual shifts, unchanged terms, and complete-overlap endpoints in float64 with an absolute tolerance of $10^{-10}$ nats. Check the factorized predictor separately from the learned subclass heads.
2. **Sensitivity matrix.** For sweep $j$, divide the span of each mean risk component $i$ by the span of the intended mean component $j$, using $R_{\mathrm{res}}$, $R_{\mathrm{spec}}$, and average member excess risk. Report spans directly when the intended span is zero. Use off-diagonal ratios below $0.05$ as the empirical isolation criterion for the learned controls.
3. **Risk identity.** Check that mean member oracle cross-entropy equals $R_{\mathrm{res}}(x)+R_{\mathrm{spec}}(x)+\bar R_{\mathrm{exc}}(x)$ at each sweep point, where $\bar R_{\mathrm{exc}}$ averages the KL from the oracle distribution to each member prediction. Report the ensemble KL and BALD alongside it.

---


## Experiment 8: Estimator Coupling & Compute Order ($\hat{L}_{\text{single}}$, $\hat{L}^{(1)}$, $\hat{L}^{(2)}$, and $\hat{R}_{\mathrm{exc}}$)

This experiment directly answers whether you must minimize epistemic uncertainty *before* computing specification uncertainty, and compares single-model vs. ensemble specification estimators.

### Processes & Construction

* **Static CpG Island**, using the three-component candidate from the [selection catalog](../../../src/sea_hmm/selection/catalog.py). Use the first-batch CpG prefix length $t=16$, maximum lookahead $k=8$, and $0.85$ probability on the matching target class. The two other classes each receive $0.075$. The static target depends on the chosen component. [First-batch CpG settings](../01batch/exp02.md#setup)
* **Anchored Mess3**, using its [base configuration](../../../cfg/process/base/anchored_mess3.yaml). Evaluate both processes at $k\in\{1,2,4,8\}$.

### Setup

Use the $N$-grid from Experiment 5 and the high-data setting $N=100{,}000$ for the epoch sweep at $e\in\{1,2,5,10,25,50\}$. Use $M=3$ members per architecture and process and 1,024 episodes each for validation and test, following the [first-batch evaluation](../01batch/exp02b.md).

Draw $K=128$ HMM continuations $x'^{(1:K)}\sim p(x'\mid x)$ of length $8$ per prefix and truncate the same draws at each shorter horizon. Share prefixes and draws across estimators, members, architectures, training sizes, and checkpoints. Use the [self-consistent estimators from Experiment 2](../01batch/exp02.md), which compute the prefix predictive distribution by averaging the continuation predictions. Treat a learned continuation sampler $\hat p(x'\mid x)$ as a separate comparison.

1. **Single-model lower bound:** $\hat{L}_{\text{single}}(x; k) = \hat{I}(Y; X' \mid x; \theta_1)$ (no ensemble).
2. **Ensemble Idea 1 (inside each member):** $\hat{L}^{(1)}(x; k) = \frac{1}{M}\sum_{m=1}^M \hat{I}(Y; X' \mid \Theta = \theta_m, x)$.
3. **Ensemble Idea 2 (after marginalizing $\Theta$):** $\hat{L}^{(2)}(x; k) = \hat{I}(Y; X' \mid x)$ evaluated with $\bar{q}$.
4. **Epistemic disagreement:** $\hat{R}_{\mathrm{exc}}(x) = \hat{I}(Y; \Theta \mid x)$ from the direct prefix predictions, as in Experiment 5. Report both oracle excess risks to check how the reliability threshold relates to model error.

Benchmark all three specification estimators against $L_{\text{oracle}}(x;k)$ and exact $R_{\mathrm{spec}}(x)$. For an oracle gain estimated from HMM draws, report its Monte Carlo error separately from predictor error.

At these settings, a 256-prefix static CpG oracle check with seed 42 gave mean $R_{\mathrm{spec}}$ of $0.5713$ nats and mean gain at $k=8$ of $0.00105$ nats (standard error $0.00015$ across prefixes). Use this low-gain case to test estimator error when the available continuation provides little clarification.

### Hypotheses

* **H8.1 (Ordering and gap).** With a shared continuation law, $\Theta$ and $X'$ are conditionally independent given $x$ in the predictive joint. The chain rule gives $\hat{L}^{(1)}-\hat{L}^{(2)}=\hat I(X';\Theta\mid Y,x)\ge 0$ with shared, consistently weighted draws. Test whether the gap correlates with direct prefix BALD and shrinks as $N$ grows.


* **H8.2 (Compute order).** Test whether early checkpoints underestimate oracle gain and whether later checkpoints can overstate it through spurious sensitivity to continuations. Test whether waiting for lower epistemic disagreement improves the reliability of $\hat L$.
* **H8.3 (Ensemble smoothing).** In intermediate-$R_{\mathrm{exc}}$ regimes, $\hat{L}^{(2)}$ exhibits a lower bound-violation rate and lower MAE against $L_{\text{oracle}}$ than both $\hat{L}_{\text{single}}$ and $\hat{L}^{(1)}$.

### Validation Checks

1. **Epistemic-to-Spec Phase Diagram:** Plot bound-violation rate $P(\hat{L}(x; k) > R_{\mathrm{spec}}(x) + 10^{-3})$ and MAE $\vert{}\hat{L} - L_{\text{oracle}}\vert{}$ as a function of $\hat{R}_{\mathrm{exc}}$. Select the **reliability threshold** $\tau_{\text{epi}}$ on validation data and report test violation rate, MAE, and the fraction of prefixes below the threshold. Use $5\%$ as the target violation rate.
2. **Gap-Epistemic Correlation:** Measure Pearson/Spearman correlation between $\hat{L}^{(1)} - \hat{L}^{(2)}$ and $\hat{R}_{\mathrm{exc}}$ across checkpoints.
3. **Order Decision Rule:** Compare the first checkpoint that meets the validation reliability target with earlier checkpoints. Report the change in test error and violations alongside the training steps required.

---

## Experiment 9: Specification-Guided Training (Curriculum, Reweighting, and Active Clarification)

Here we test whether $R_{\mathrm{spec}}$ (and its empirical lower bound $\hat{L}(x; k)$) can actively improve model convergence, test NLL, and epistemic uncertainty $R_{\mathrm{exc}}$.

### Process and target distribution

Use **static Gaussian switching** with four equally likely HMM components. The component drawn at the start is the intent and stays fixed for the episode. Every component has two hidden regimes with stay probability $0.95$, switch probability $0.05$, and stationary initialization. Its emission means are $(-1,b)$ and $(1,b)$, with independent unit standard deviations in both coordinates. Draw the initial prefix length $t$ uniformly from the integers $4$ through $48$.

| Component offset $b$ | Probability of its matching class | Probability per other class | Target-row entropy (nats) |
| ---: | ---: | ---: | ---: |
| $-0.9$ | $0.55$ | $0.15$ | $1.1825$ |
| $-0.3$ | $0.85$ | $0.05$ | $0.5875$ |
| $0.3$ | $0.55$ | $0.15$ | $1.1825$ |
| $0.9$ | $0.85$ | $0.05$ | $0.5875$ |

### Setup

Compare three intervention families against **standard uniform ERM**. For each of five paired seeds, share $5{,}000$ training episodes and fixed cohorts of $1{,}024$ validation and $1{,}024$ test episodes across policies and architectures. Use three members per Transformer or LSTM ensemble and train for 50 epochs per policy at matched optimizer-step budgets. Use uniform training for the first five epochs.

1. **Specification-ordered curriculum.** Rank training prefixes by oracle $R_{\mathrm{spec}}(x)$ or by $\hat{L}(x;k)$ after warmup. In epochs 6–15, visit the uncertainty quintiles in ascending order and shuffle within each quintile. Resume uniform shuffling in epoch 16.
2. **Specification-aware loss reweighting.** Use $w(x)=\exp(-\beta\,\hat{L}(x;k))$ to down-weight ambiguous prefixes and $w(x)=1+\beta\,\hat{L}(x;k)$ to up-weight them. Test $\beta\in\{2,8\}$ after warmup and normalize weights to mean one per minibatch. Compare constant $\beta$ with linear annealing to zero over epochs 36–50.
3. **Active clarification.** After epochs 5, 15, 25, and 35, select $B=250$ eligible prefixes whose suffixes are still hidden. Reveal the next $k=16$ tokens from each original trajectory and preserve the episode target. Each policy acquires $16{,}000$ suffix tokens in total. Restrict each policy to original prefixes with $t\le32$ so the extended views stay within the 48-token context range seen during warmup. Compare these acquisition policies.

   * Specification bound $\hat{L}^{(2)}(x; k)$
   * Epistemic BALD $\hat{R}_{\mathrm{exc}}(x)$
   * Total predictive entropy $H(\bar{q}_x)$
   * Random selection

### Oracle pilot

The pilot drew 20,000 prefixes with seed 42. It computed the exact component posterior from the sum of second-coordinate observations and estimated finite-horizon gain using 20-point Gauss–Hermite quadrature per component. About $65.0\%$ of sampled prefixes were eligible for acquisition. Among eligible prefixes, $12.8\%$ fell jointly in the highest residual-uncertainty quartile and the lowest specification-uncertainty quartile.

| Lookahead $k$ | Mean oracle gain on eligible prefixes (nats) | Interquartile range (nats) |
| ---: | ---: | ---: |
| 8 | 0.0562 | 0.0054–0.1031 |
| 16 | 0.0899 | 0.0120–0.1623 |

### Hypotheses

* **H9.1 (Curriculum):** Easy-to-hard ($R_{\mathrm{spec}}$-ordered) curriculum reaches target $R_{\mathrm{exc}}$ in fewer epochs than uniform ERM by avoiding early gradient noise from state-ambiguous labels.
* **H9.2 (Reweighting Trade-off):** Down-weighting high-$R_{\mathrm{spec}}$ samples lowers epistemic variance on well-specified inputs but may hurt calibration on ambiguous prefixes unless $\beta$ is annealed to $0$ late in training.
* **H9.3 (Active Clarification):** Selecting samples to clarify via $\hat{L}^{(2)}(x; k)$ outperforms total entropy $H(\bar{q}_x)$ and random selection, reducing both test NLL and $R_{\mathrm{exc}}$.

### Validation Checks

1. **Learning Curves:** Plot oracle ensemble excess risk, oracle average member excess risk, BALD, test NLL, and ECE against training steps or acquired suffix tokens.
2. **Area under the learning curve.** Compare curriculum and reweighting to uniform ERM at matched training steps. Compare active policies to random and total-entropy selection at matched suffix-token budgets. Use paired comparisons across the same five seeds.
3. **Acquisition diagnostic.** Report the fraction of selected prefixes above the 75th percentile of oracle $R_{\mathrm{res}}$ and below the 25th percentile of oracle $R_{\mathrm{spec}}$. Set both cutoffs on eligible validation prefixes.

---

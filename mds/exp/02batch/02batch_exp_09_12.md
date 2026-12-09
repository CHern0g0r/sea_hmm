# Epistemic uncertainty experiments

## Experiment 5: Epistemic Uncertainty Approximation Boundaries ($N$ and Ensemble Size $M$)

Under log loss, measure excess risk against the oracle target distribution $p_x = p(Y \mid x)$. Report both the excess risk of the averaged ensemble prediction and the average excess risk of its individual members. Test how closely BALD tracks each risk, using average member risk as the primary reference for selecting ensemble size.

### Processes & Construction

All base processes.


### Setup

* For each base process, train **Transformer** and **LSTM** pools at $N \in \{200, 500, 1\text{k}, 5\text{k}, 20\text{k}, 100\text{k}\}$. Share one fixed training cohort across architectures and members at each $N$. Use the first $N$ episodes of a common training pool so the cohorts are nested. Use independent member initializations and minibatch shuffles. Share fixed validation and test cohorts across training sizes, members, and architectures.
* Use the Exp2b variable-lookahead recipe, drawing one lookahead from $0$ through the configured $k$ per training episode per epoch. Compute the excess-risk and BALD scores at the configured prefix length.
* Train 40 members per process, architecture, and $N$. Evaluate $M \in \{2, 3, 5, 8, 12, 20, 40\}$ using repeated draws of distinct members from this pool. Evaluate the full pool once at $M=40$.

For each evaluated ensemble, let $q_m(x)$ be member $m$'s prediction and $\bar{q}_x = M^{-1}\sum_m q_m(x)$. Compute three per-prefix scores.

1. **Oracle ensemble excess risk** is $R_{\mathrm{exc}}^{\mathrm{ens}}(x) = D_{\mathrm{KL}}(p_x \Vert{} \bar{q}_x)$.
2. **Oracle average member excess risk** is $\bar{R}_{\mathrm{exc}}(x) = M^{-1}\sum_m D_{\mathrm{KL}}(p_x \Vert{} q_m(x))$.
3. **BALD** is $\hat{R}_{\mathrm{exc}}(x) = H(\bar{q}_x) - M^{-1}\sum_m H(q_m(x)) = M^{-1}\sum_m D_{\mathrm{KL}}(q_m(x) \Vert{} \bar{q}_x)$.

The gap between average member risk and ensemble risk is the Jensen gap for the log predictions, weighted by $p_x$. BALD measures disagreement among the member predictions.

### Hypotheses

* **H5.1 (Scaling & Bias Floor):** Both $\bar{R}_{\mathrm{exc}}$ and $\hat{R}_{\mathrm{exc}}$ follow power-law decay $O(N^{-\gamma})$, but $\hat{R}_{\mathrm{exc}}$ systematically underestimates $\bar{R}_{\mathrm{exc}}$ whenever shared inductive bias $D_{\mathrm{KL}}(p_x \Vert{} \bar{q}_x)$ dominates (e.g., very small $N$ or under-parameterized architectures).
* **H5.2 (Ensemble saturation).** Test whether BALD variance decays approximately as $O(1/M)$ after accounting for sampling from a finite member pool, and whether Spearman rank correlation $\rho(\hat{R}_{\mathrm{exc}}, \bar{R}_{\mathrm{exc}})$ plateaus at $M^* \in [5, 12]$.

### Validation Checks

1. **BALD versus oracle risk.** On the held-out test cohort, report both oracle risks and BALD for each $(N,M)$, along with Spearman correlation and mean signed error against each oracle risk. Plot the ratio of mean ensemble excess risk to mean BALD across $N$ where the denominator is positive.
2. **Select $M^*$ on validation.** For each process, architecture, and $N$, select the smallest candidate whose mean Spearman correlation with average member risk reaches $98\%$ of the full-pool correlation and whose validation-set mean BALD has a coefficient of variation below $5\%$ across member subsets. Use $M=40$ as a flagged fallback when no smaller candidate qualifies, or when the reference correlation is nonpositive or undefined. Report the selected size and test performance.

---


## Experiment 6: Epistemic Uncertainty as an Out-of-Distribution (OOD) Detector

A strong OOD detector must flag shifted processes **without** raising false alarms on in-distribution (ID) inputs that simply have high specification uncertainty (short/ambiguous prefixes) or high residual aleatoric noise.

### Tracks and ID processes

In the **anchored** construction, a single HMM generates the episode and intent is its hidden state at the configured anchor. A dynamics shift changes how that state evolves and how much the observed sequence tells us about the state at the anchor.

In the **static** construction, intent is the HMM component drawn at the start and used for the whole episode. The hidden state can still switch within that component. A dynamics shift changes the transition matrix of each component and can change how easily the sequence reveals which component was drawn.

| Track | ID configurations | Prefix $t$ | Lookahead $k$ |
| --- | --- | ---: | ---: |
| Anchored Mess3 | Base Mess3 with three states and three symbols. [Anchored Mess3](../../../cfg/process/base/anchored_mess3.yaml) | 32 | 32 |
| Static Mess3 | Two binary mixtures, each pairing base Mess3 with a variant that smooths either transitions or emissions. The three-class control pairs base Mess3 with two copies of the emission-smoothed variant. [Transition-smoothed mixture](../../../cfg/process/base/static_mess3_smooth_tr.yaml), [emission-smoothed mixture](../../../cfg/process/base/static_mess3_smooth_em.yaml), [three-class control](../../../cfg/process/base/static_mess3_three_class.yaml) | 32 | 32 |
| Anchored Gaussian switching | Two regimes with means $-1$ and $+1$, standard deviation $1$, and stay probability $0.95$. [Anchored Gaussian](../../../cfg/process/base/anchored_gaussian.yaml) | 128 | 16 |
| Static Gaussian switching | Two three-component mixtures of two-regime HMMs. Components differ in stay probability in the dynamics-only case and in second-coordinate mean in the mean-separated case. [Dynamics-only mixture](../../../cfg/process/base/static_gaussian_dynamics_only.yaml), [mean-separated mixture](../../../cfg/process/base/static_gaussian_mean_separated.yaml) | 8 | 32 |

### Near- and far-OOD process variants

Apply each shift to the anchored HMM or once to **every** component of the static mixture. Keep the observation space, anchor displacement, component priors, and $p(y \mid z)$ fixed within each ID–OOD comparison. Dynamics shifts keep the emissions fixed. Emission shifts keep the transitions fixed. Use the same stationary initialization convention as ID.

| Shift | Mess3, anchored and static | Gaussian switching, anchored and static |
| --- | --- | --- |
| Near dynamics | Reduce each diagonal transition probability by $0.05$ and split the removed mass evenly between the two off-diagonals. | Reduce each regime's stay probability $s$ by $0.05$ and add that mass to its switch probability. |
| Far dynamics | Use $A_{\mathrm{OOD}} = 0.05A_{\mathrm{ID}} + 0.95C$, where $C$ cycles through the existing states $0 \to 1 \to 2 \to 0$. | Set the stay probability to $0.05 + 0.15s$. Most steps switch regimes, giving a strong alternation signal. |
| Near emissions | Reduce each diagonal emission probability by $0.05$ and split the removed mass evenly over the other two symbols. Base Mess3 moves from $0.85$ to $0.80$. | Add $0.20$ to each regime mean in the scalar or first coordinate. Keep standard deviations and the second coordinate fixed. |
| Far emissions | With probability $0.80$, replace the emitted symbol with an independent draw from $(0.90, 0.05, 0.05)$. Equivalently, mix every emission row with this distribution using weight $0.80$. | Add $3.00$ to each regime mean in the scalar or first coordinate. Keep standard deviations and the second coordinate fixed. |

#### Transition probabilities by configuration

The ID and near-OOD columns show the probability of staying in the current hidden state. For far-OOD Mess3, each triple gives the probabilities of staying, moving forward along the cycle, and moving backward along the cycle. For far-OOD Gaussian switching, the table gives the stay probability, and the remaining mass is the probability of switching to the other regime. Static values are listed in component order.

| ID configuration | ID stay probability | Near-OOD stay probability | Far-OOD transitions |
| --- | --- | --- | --- |
| Anchored Mess3 | $0.90$ | $0.85$ | $(0.045,\ 0.9525,\ 0.0025)$ |
| Static Mess3, transition-smoothed | $0.90,\ 0.50$ | $0.85,\ 0.45$ | $(0.045,\ 0.9525,\ 0.0025)$ and $(0.025,\ 0.9625,\ 0.0125)$ |
| Static Mess3, emission-smoothed and three-class | $0.90$ in every component | $0.85$ in every component | $(0.045,\ 0.9525,\ 0.0025)$ in every component |
| Anchored Gaussian switching | $0.95$ | $0.90$ | $0.1925$ |
| Static Gaussian switching, dynamics-only | $0.55,\ 0.80,\ 0.95$ | $0.50,\ 0.75,\ 0.90$ | $0.1325,\ 0.1700,\ 0.1925$ |
| Static Gaussian switching, mean-separated | $0.95$ in every component | $0.90$ in every component | $0.1925$ in every component |

Both dynamics shifts preserve the stationary single-observation distribution in each component, and therefore in each static mixture. In the three-class Mess3 control, $z_2$ and $z_3$ receive identical perturbations. Their equal priors and observation laws give them equal posterior probabilities under ID and OOD.

Check severity on independent pilot prefixes by estimating $d_t = \mathbb{E}_{x \sim p_{\mathrm{OOD}}}[\log p_{\mathrm{OOD}}(x)-\log p_{\mathrm{ID}}(x)]/t$ with the HMM forward algorithm. For static cases, evaluate the full mixture likelihood by summing over components with their priors. Check that the far shift's 95% Monte Carlo interval for $d_t$ lies above the near shift's interval within each ID configuration and shift type.

For the architecture comparison, pilot-calibrate one additional dynamics variant and one emission variant per ID case at $d_t \approx 0.05$ nats per observation. Interpolate the changed parameters between ID and the far variant, using one weight for all components of a static mixture. Freeze the shifts before evaluating detectors.

### Setup

* Use the seven ID configurations above at $N=5{,}000$ and $N=100{,}000$. Share nested ID training cohorts and fixed validation and test cohorts across **Transformer** and **LSTM** members, following the Experiment 5 training recipe. Reuse Experiment 5 checkpoints for matching training conditions. Use the configured prefix length for the main evaluation and hold it fixed across ID and OOD. Use matched $t=32$ runs with ensembles trained at that length to compare the existing anchored and static tasks within each family.
* At each ID configuration and $N$, report two ensemble-size comparisons. In the **architecture-specific** comparison, each architecture uses its own validation-selected $M^*$ from Experiment 5. In the **equal-size** comparison, both use $M=\max(M^*_{\mathrm{Transformer}},M^*_{\mathrm{LSTM}})$. Use a fixed member order within each architecture so the smaller ensemble is a subset of the larger one. Score both settings on the same ID and OOD prefixes.
* Evaluate **Full-ID** and **Hard-ID (specification)**, the top quintile of ID prefixes by oracle $R_{\mathrm{spec}}$. The base target tables have equal entropy across rows, so $R_{\mathrm{res}}$ is constant within each ID case. For a **Hard-ID (residual)** control, train a separate ensemble with a head that assigns the first intent $0.60$ probability on its matching class and spreads the remaining $0.40$ evenly over the other classes. Keep the other rows as configured and use this head for ID and all corresponding OOD shifts. Evaluate the top quintile of ID prefixes by oracle $R_{\mathrm{res}}$ against OOD and report the control alongside its own Full-ID result.
* For the matched-length and residual-head controls, train members with the corresponding data and reuse the ensemble sizes selected for the main ID condition at the same $N$.

Score every prefix with five detectors.

1. **Epistemic disagreement (SEA)** measures $\hat{R}_{\mathrm{exc}}(x) = I(Y; \Theta \mid x)$.
2. **Total predictive entropy** measures $H(\bar{q}_x)$.
3. **Expected member entropy** measures $\frac{1}{M}\sum_m H(q_{x,\theta_m})$ as a proxy for $R_{\mathrm{spec}} + R_{\mathrm{res}}$.
4. **Specification lower bound** measures $\hat{L}^{(2)}(x; k)$ using continuations from the ID process for every prefix.
5. **Oracle log-likelihood ratio** measures $\log p_{\mathrm{OOD}}(x) - \log p_{\mathrm{ID}}(x)$ for the designated shift.

### Hypotheses

* **H6.1 (Severity).** Within a shift type and ID case, $\hat{R}_{\mathrm{exc}}$ achieves higher AUROC on far-OOD than on near-OOD. Mean disagreement increases with measured prefix divergence $d_t$.
* **H6.2 (Disentanglement on Hard-ID).** Epistemic disagreement loses less AUROC on Hard-ID and yields a lower false-positive rate at 95% OOD recall than total predictive entropy. Test this separately for specification and residual uncertainty.
* **H6.3 (Architecture sensitivity).** The Transformer–LSTM performance gap differs between dynamics and emission shifts at comparable $d_t$. Evaluate this interaction within the anchored and static tracks at equal ensemble size, and report the architecture-specific $M^*$ comparison alongside it.

### Validation Checks

1. **Per-shift detection.** Report AUROC, AUPRC at a fixed OOD prevalence, and FPR@95%TPR for each ID configuration, architecture, training size, ensemble-size comparison, shift, and ID cohort. Use the same held-out prefixes when comparing detectors.
2. **Hard-ID degradation.** For each Hard-ID cohort, compute $\Delta \mathrm{AUROC} = \mathrm{AUROC}_{\mathrm{Full-ID}} - \mathrm{AUROC}_{\mathrm{Hard-ID}}$ within the same target-head condition. Use paired bootstrap intervals to compare the degradation and Hard-ID FPR@95%TPR of disagreement and total entropy.
3. **Distance calibration.** Report $d_t$ with a Monte Carlo interval for each shift. Plot mean $\hat{R}_{\mathrm{exc}}$ against $d_t$ and report Spearman correlation within each ID configuration. Compare near and far at fixed shift type.

# Experimental Design: Dataset Features & Predictor Selection for HMM-SEA

This document defines a structured, three-stage experimental suite to select:
1. **Data-generation parameters** across `Mess3`, `cpg_island`, and `Gaussian regime switching` under both hidden-state constructions (Construction A: anchored state $Z = z_{t^*}$; Construction B: static HMM index $Z$).
2. **Predictor architecture and hyperparameters** comparing **Transformer** and **LSTM** models for $q(y \mid x)$.
3. **Dataset split sizes** ($N_{\mathrm{train}}, N_{\mathrm{val}}, N_{\mathrm{test}}$) that cleanly separate high-epistemic (low-data) and near-Bayes (high-data) regimes.

---

## 1. Evaluation Metrics

Because the ground-truth HMMs are known, we compute the exact Bayes-optimal posterior $p(y \mid x)$ via Forward–Backward (Construction A) or per-component likelihoods (Construction B). This lets us evaluate **data-generation quality** and **predictor quality** separately.

### 1.1 Data-Generation Quality Metrics (Oracle-Level, No Training)
For a candidate dataset configuration evaluated over $M = 5{,}000$ sampled prefixes $x = x_{1:t}$:
* **Mean Specification Uncertainty:** $\overline{R}_{\mathrm{spec}} = \mathbb{E}_X[R_{\mathrm{spec}}(X)] = \mathbb{E}_X[I(Y; Z \mid X)]$.
* **Specification Dynamic Range:** $\mathrm{IQR}(R_{\mathrm{spec}}(X))$ (interquartile range across prefixes) to ensure prefixes vary from near-certain to highly ambiguous.
* **Residual Aleatoric Separation Ratio:** $\rho_{\mathrm{res}} = \overline{R}_{\mathrm{res}} / (\overline{R}_{\mathrm{spec}} + \overline{R}_{\mathrm{res}})$, ensuring residual noise is non-zero so we can verify $L(x; k)$ does not leak into $R_{\mathrm{res}}$.
* **Asymptotic Tightness / Lookahead Efficiency:** $\eta(k) = \mathbb{E}_X[L(X; k)] / \overline{R}_{\mathrm{spec}} \in [0, 1]$, measuring how much of $R_{\mathrm{spec}}$ is captured by lookahead horizon $k$.

### 1.2 Predictor Quality Metrics (Model-Level)
For a trained predictor $q(y \mid \cdot)$ evaluated on held-out prefixes $x$ and continuations $x'$:
* **Mean Excess Risk (Epistemic Error):**
  $$\mathcal{E}_{\mathrm{KL}} = \frac{1}{N_{\mathrm{eval}}} \sum_{i=1}^{N_{\mathrm{eval}}} D_{\mathrm{KL}}\!\big(p(y \mid x_i) \,\|\, q(y \mid x_i)\big)$$
  *(Evaluated separately on unclarified prefixes $x_{1:t}$ and clarified continuations $x_{1:t+k}$ to ensure $q$ generalizes across both lengths.)*
* **Empirical Lower-Bound MAE:** $\mathrm{MAE}_L = \frac{1}{N_{\mathrm{eval}}} \sum_i |\hat{L}(x_i; k) - L(x_i; k)|$.
* **Bound Violation Rate:**
  $$V_\delta = \frac{1}{N_{\mathrm{eval}}} \sum_{i=1}^{N_{\mathrm{eval}}} \mathbb{I}\!\left[\hat{L}(x_i; k) > R_{\mathrm{spec}}(x_i) + \delta\right], \quad \delta = 0.01 \text{ nats}$$
* **Rank Correlation:** Spearman $\rho_{\mathrm{rank}}\big(\hat{L}(x; k),\, R_{\mathrm{spec}}(x)\big)$.
* **Inference Latency:** Wall-clock time (ms) to evaluate $K = 32$ rollouts per prefix on a batch of 256 prefixes.

---

## 2. Staged Experimental Protocol

To avoid a combinatorial explosion across 3 processes $\times$ 2 constructions $\times$ 2 architectures $\times$ hyperparameters, run the search as a **three-stage funnel**:

1. **Stage 1 (Oracle Data-Generation Sweep):** Zero neural training. Fast exact inference to lock in the best HMM mixtures (Construction B), anchor displacements (Construction A), and $(t, k)$ pairs.
2. **Stage 2 (Architecture & Hyperparameter Sweep):** Train Transformer vs. LSTM on the winning Stage 1 datasets using a fixed mid-large training budget ($N_{\mathrm{train}} = 50{,}000$).
3. **Stage 3 (Dataset Size & Split Stability Sweep):** Fix the winning Transformer and LSTM configs from Stage 2 and sweep $N_{\mathrm{train}}, N_{\mathrm{val}}, N_{\mathrm{test}}$ to establish scaling curves and final split sizes.

---

## 3. Detailed Experiment Specifications

### Stage 1: Oracle Data-Generation Sweeps

#### Experiment 1A: Construction B — Mixture Composition (Static $Z$)
In Construction B, $Z \in \{1, \dots, M\}$ selects which HMM $\mathcal{M}_Z$ generates the entire sequence $x_{1:t+k}$. All components in a mixture must share the same observation space (alphabet size $|\mathcal{A}|$ for discrete, dimension $d$ for continuous).

Test **two mixture families** per process type:
1. **Discrete Mixtures (`Mess3` & `cpg_island`):**
   * *B1 — Mess3 Parameter-Shift Mixture ($M=3$, $|\mathcal{A}|=3$):* Three `Mess3` HMMs with distinct $(\alpha, x)$ pairs, e.g., $(0.85, 0.05)$, $(0.70, 0.15)$, $(0.60, 0.05)$, testing identifiability from both emission sharpness and switching rate.
   * *B2 — CpG Island Regime Mixture ($M=2$ or $3$, $|\mathcal{A}|=4$):* Custom `cpg_island` HMMs with identical marginal nucleotide frequencies but different $C \to G$ transition probabilities (e.g., high-CpG, mid-CpG, background).
   * *B3 — Cross-Topology Discrete Mixture ($M=3$, $|\mathcal{A}|=4$):* Pad `Mess3` to 4 symbols (or use 4-state `Mess3` variant) mixed with `cpg_island` variants to test structurally distinct transition topologies.
2. **Continuous Mixtures (`Gaussian regime switching`):**
   * *B4 — Mean/Variance-Separated Mixture ($M=3$, $d=2$):* Three 2-state Gaussian HMMs differing in regime means $\mu$ or switching stickiness $A_{ii}$, sweeping Mahalanobis separation $\Delta_\mu \in \{0.5, 1.0, 2.0\}$.
   * *B5 — Dynamics-Only Mixture ($M=3$, $d=2$):* Identical stationary emission marginals across components, differing only in transition matrix $A$ (fast-switching vs. sticky regimes).

*Target head $p(y \mid z)$:* Fix a symmetric noisy categorical head with $|\mathcal{Y}| = M$ classes where $p(y = z \mid z) = 1 - \epsilon_y$ and $p(y \neq z \mid z) = \epsilon_y / (M - 1)$, with $\epsilon_y = 0.15$ (ensuring non-zero $R_{\mathrm{res}}$).

#### Experiment 1B: Construction A — Anchor Displacement ($\Delta$)
In Construction A, a single HMM generates $x_{1:t+k}$, and $Z = z_{t^*}$ is the hidden state at an anchored time step $t^*$. Define the **anchor displacement** relative to the prefix end $t$:
$$\Delta = t - t^*$$
* $\Delta = 0$ ($t^* = t$): Anchor is at the **end of the prefix**. Unclarified inference is causal filtering $p(z_t \mid x_{1:t})$; clarification $x_{t+1:t+k}$ adds right-hand smoothing context.
* $\Delta > 0$ ($t^* = t - \Delta$): Anchor is **inside the prefix** (already has $\Delta$ steps of right-hand context before clarification).
* $\Delta < 0$ ($t^* = t + |\Delta|$): Anchor is in the **future** relative to $x_{1:t}$ (requires forward state rollout $A^{|\Delta|}$ before clarification, and smoothing once $k \ge |\Delta|$).

*Sweep:* For each of `Mess3`, `cpg_island`, and `Gaussian regime switching`, fix $t = 32, k = 16$ and sweep:
$$\Delta \in \{-4, -2, 0, +2, +4, +8\}$$
*What to measure:* $\overline{R}_{\mathrm{spec}}$, $\eta(k)$, and the irreducible gap $H(Z_{t^*} \mid X_{1:\infty})$ approximated at $k = 64$. (Expect $\Delta > 0$ to shrink $R_{\mathrm{spec}}$ rapidly because $z_{t^*}$ is already smoothed by $x_{t^*+1:t}$; expect $\Delta = 0$ or $\Delta = -1, -2$ to give the strongest clarification signal.)

#### Experiment 1C: Context Length ($t$) and Lookahead Horizon ($k$)
For the top candidate mixtures (from 1A) and anchor displacements (from 1B), sweep:
* **Prefix / context length:** $t \in \{8, 16, 32, 64, 128\}$
* **Lookahead horizon:** $k \in \{1, 2, 4, 8, 16, 32\}$

*What to measure:* Plot $\overline{R}_{\mathrm{spec}}(t)$ vs. $t$ and $\eta(t, k)$ vs. $k$.
* In **Construction B**, as $t$ grows too large, $p(z \mid x_{1:t})$ collapses to a delta function and $\overline{R}_{\mathrm{spec}} \to 0$ (no ambiguity left to clarify). Choose $t$ in the **intermediate regime** where $R_{\mathrm{spec}}$ is still substantial.
* In **Construction A**, $t$ should exceed the HMM's burn-in / mixing time so filtering beliefs are stationary, while $k$ should span from $\eta(k) \approx 0.25$ up to near-saturation.

---

### Stage 2: Predictor Architecture & Hyperparameter Sweep

Run Stage 2 on the **selected Stage 1 datasets** (at least 1 discrete and 1 continuous process for both Construction A and Construction B).

#### Input & Training Protocol (Shared Across Models)
* **Variable-Length Training:** To allow a single predictor $q(y \mid \cdot)$ to evaluate both $x_{1:t}$ and $x_{1:t+k}$ without distribution shift, sample sequence lengths uniformly from $[t_{\min}, t + k_{\max}]$ during training (or train with causal/masked prefix losses at multiple lengths).
* **Input Encoding:**
  * *Discrete (`Mess3`, `cpg_island`):* Learned token embedding of size $d$.
  * *Continuous (`Gaussian`):* Linear projection $\mathbb{R}^{d_{\mathrm{obs}}} \to \mathbb{R}^{d}$ + LayerNorm.
  * *Construction A Anchor Indicator:* Add a binary anchor-position channel/embedding indicating $t^*$ (or pool the hidden state specifically at index $t^*$).
* **Loss Function:** Cross-entropy loss $-\log q(y \mid x)$ against sampled labels $y \sim p(y \mid z)$ (proper log score).
* **Early Stopping:** Monitor validation excess risk $\mathcal{E}_{\mathrm{KL}}$ every epoch; patience = 10 epochs; max epochs = 100.

#### Hyperparameter Grid

| Factor | Transformer (`Encoder-only / Causal`) | LSTM (`Unidirectional / Bidirectional`*) |
| :--- | :--- | :--- |
| **Number of layers** | $\{2, 4, 6\}$ | $\{1, 2, 4\}$ |
| **Layer size ($d_{\mathrm{model}} / d_{\mathrm{hidden}}$)** | $\{32, 64, 128, 256\}$ | $\{32, 64, 128, 256\}$ |
| **Attention heads** | $d_{\mathrm{model}} / 16$ (min 2, max 8) | N/A |
| **Feedforward dim** | $4 \times d_{\mathrm{model}}$ | N/A |
| **Positional encoding** | Sinusoidal vs. RoPE / Learned | N/A |
| **Optimizer** | `AdamW` vs. `Adam` | `AdamW` vs. `Adam` vs. `RMSprop` |
| **Learning rate** | $\{10^{-4}, 3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}\}$ | $\{3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}\}$ |
| **Weight decay** | $\{0, 10^{-4}, 10^{-2}\}$ | $\{0, 10^{-4}, 10^{-2}\}$ |
| **LR scheduler** | Cosine decay with 5% warmup vs. Constant | ReduceLROnPlateau vs. Cosine decay |
| **Dropout** | $\{0.0, 0.1\}$ | $\{0.0, 0.1\}$ |
| **Gradient clipping** | Global norm $1.0$ | Global norm $1.0$ |

*\*Note on LSTM directionality:* For **Construction B** (sequence-level $Z$), unidirectional LSTM (last hidden state) is natural and supports $O(k)$ incremental state caching during $K$ rollouts. For **Construction A** (anchored $z_{t^*}$), test **Bidirectional LSTM** (pooling at $t^*$) vs. Unidirectional LSTM (pooling at $t+k$), since smoothing requires backward information flow from $x_{t^*+1:t+k}$ to $t^*$.

*Search Strategy:* Use a **random/Sobol search (24–32 trials per model class)** or **coordinate sweep** (fix default AdamW `lr=1e-3, wd=1e-4` to pick depth/width first, then sweep optimizer/LR/WD/dropout on the top 2 sizes). Repeat the top 3 configs per model class across **3 random seeds**.

---

### Stage 3: Dataset Size Scaling & Split Validation

Using the winning Transformer and LSTM configurations from Stage 2:
1. **Training Set Size Sweep:**
   $$N_{\mathrm{train}} \in \{10^3,\; 3\times 10^3,\; 10^4,\; 3\times 10^4,\; 10^5,\; 3\times 10^5\}$$
   *Plot:* $\mathcal{E}_{\mathrm{KL}}$, $V_\delta$, and $\rho_{\mathrm{rank}}$ vs. $N_{\mathrm{train}}$ on a log-scale x-axis.
   *Goal:* Identify two operating points:
   * **Near-Bayes Regime ($N_{\mathrm{high}}$):** Where $\mathcal{E}_{\mathrm{KL}}$ plateaus and $V_\delta$ approaches 0 (used to validate exact SEA properties).
   * **Epistemic-Stress Regime ($N_{\mathrm{low}}$):** Where $\mathcal{E}_{\mathrm{KL}}$ is comparable to $\overline{R}_{\mathrm{spec}}$ (used to test ensemble/epistemic estimators).
2. **Validation & Test Set Sizing ($N_{\mathrm{val}}, N_{\mathrm{test}}$):**
   * Generate a large pool of $20{,}000$ independent sequences (zero overlap with train).
   * Bootstrap sub-samples of size $N \in \{10^3, 2.5\times 10^3, 5\times 10^3, 10^4\}$ and compute the 95% confidence interval width for $\mathcal{E}_{\mathrm{KL}}$ and $V_\delta$.
   * Pick the smallest $N_{\mathrm{val}}$ and $N_{\mathrm{test}}$ whose 95% CI half-width is $< 5\%$ of the metric value.

---

## 4. Decision Rules

### 4.1 Rules for Choosing the Data-Generation Setup

A data-generation configuration is **accepted** only if it passes all four hard gates:

1. **Non-Trivial Specification Signal:**
   $$\overline{R}_{\mathrm{spec}} \ge 0.15 \text{ nats} \quad \text{and} \quad \mathrm{IQR}(R_{\mathrm{spec}}(X)) \ge 0.10 \text{ nats}$$
   *(Rejects setups where prefixes are too long/easy or emissions are completely uninformative.)*
2. **Clean Residual Separation:**
   $$0.20 \le \rho_{\mathrm{res}} = \frac{\overline{R}_{\mathrm{res}}}{\overline{R}_{\mathrm{spec}} + \overline{R}_{\mathrm{res}}} \le 0.80$$
   *(Ensures neither $R_{\mathrm{spec}}$ nor $R_{\mathrm{res}}$ dominates trivially.)*
3. **Meaningful Clarification Gain:**
   * At the chosen max lookahead $k_{\max}$, $\eta(k_{\max}) \ge 0.50$ (Construction A) or $\eta(k_{\max}) \ge 0.80$ (Construction B).
   * At $k = 1$, $\eta(1) \le 0.70$ (so the $k$-scaling curve is not already flat at $k=1$).
4. **Anchor Displacement Rule (Construction A):**
   * Prefer $\Delta = 0$ ($t^* = t$) by default if it passes Gates 1–3, as it matches standard online causal filtering with lookahead smoothing.
   * Only use $\Delta < 0$ if $\Delta = 0$ has $\overline{R}_{\mathrm{spec}} < 0.15$ (e.g., very sharp emissions). Reject $\Delta > 0$ if $\eta(k_{\max}) < 0.30$ due to pre-existing smoothing.

**Tie-Breaking (among passing setups):** Choose the shortest $(t, k_{\max})$ that satisfies Gates 1–3 to minimize compute cost during rollout evaluation.

**Split Size Rule:**
* $N_{\mathrm{train}}$: Pick $N_{\mathrm{high}}$ as the smallest size where increasing $N_{\mathrm{train}}$ by $3\times$ reduces $\mathcal{E}_{\mathrm{KL}}$ by $< 10\%$.
* $N_{\mathrm{val}}$: Minimum size with 95% bootstrap CI half-width $< 5\%$ of $\mathcal{E}_{\mathrm{KL}}$ (typically $5{,}000$).
* $N_{\mathrm{test}}$: $2 \times N_{\mathrm{val}}$ (typically $10{,}000$), fixed across all final experiments.

---

### 4.2 Rules for Choosing the Predictor Architecture & Hyperparameters

Compare the best **Transformer** vs. the best **LSTM** (averaged over 3 seeds on the $N_{\mathrm{high}}$ regime):

1. **Hard Gate 1 — Bayes Fidelity:**
   $$\mathcal{E}_{\mathrm{KL}} \le 0.05 \times \overline{R}_{\mathrm{spec}}$$
   *(Epistemic error must be an order of magnitude smaller than the specification signal we are trying to measure.)*
2. **Hard Gate 2 — Lower-Bound Validity:**
   $$V_{0.01} \le 0.02 \quad (\text{violation rate} \le 2\%) \qquad \text{and} \qquad \rho_{\mathrm{rank}} \ge 0.95$$
3. **Hard Gate 3 — Length Consistency:**
   $$\frac{\left|\mathcal{E}_{\mathrm{KL}}(x_{1:t}) - \mathcal{E}_{\mathrm{KL}}(x_{1:t+k})\right|}{\mathcal{E}_{\mathrm{KL}}(x_{1:t}) + 10^{-6}} \le 0.25$$
   *(Prevents models that are well-calibrated on $x$ but overfit/underfit on $x'$, which artificially inflates $\hat{L}(x; k)$.)*

**Architecture Selection Rule (Transformer vs. LSTM):**
* If only one model class passes Gates 1–3, select it.
* If **both** pass Gates 1–3, compare them on a **Pareto frontier** of $(\mathcal{E}_{\mathrm{KL}}, \text{Inference Latency})$:
  * Prefer **LSTM** if its $\mathcal{E}_{\mathrm{KL}}$ is within $10\%$ of the Transformer's, because recurrent state caching makes $K$-rollout evaluation $O(k)$ instead of $O((t+k)^2)$.
  * Prefer **Transformer** if it reduces $\mathcal{E}_{\mathrm{KL}}$ by $> 15\%$ over the LSTM (especially likely in Construction A where self-attention directly attends from $t^*$ to both past and future tokens, or in `cpg_island` with long-range transition cues).
* **Hyperparameter Parsimony Rule:** Among configurations within $1$ standard error (across 3 seeds) of the lowest validation $\mathcal{E}_{\mathrm{KL}}$, always select the **smallest parameter count** (fewest layers, then smallest hidden size) to reduce overfitting in the $N_{\mathrm{low}}$ regime and speed up ensemble training.

---

## 5. Execution Checklist

1. **Run Stage 1 scripts** (CPU/GPU, ~minutes) $\rightarrow$ save oracle summary tables ($\overline{R}_{\mathrm{spec}}, \mathrm{IQR}, \rho_{\mathrm{res}}, \eta(k)$) and lock in $(t, k, \Delta)$ and mixtures.
2. **Run Stage 2 sweep** (24–32 trials per architecture on $N_{\mathrm{train}} = 50{,}000$) $\rightarrow$ log $\mathcal{E}_{\mathrm{KL}}(x)$, $\mathcal{E}_{\mathrm{KL}}(x')$, $V_\delta$, $\rho_{\mathrm{rank}}$, and rollout latency.
3. **Verify top 3 configs** per architecture across 3 seeds and apply Section 4.2 rules.
4. **Run Stage 3 scaling sweep** on the winning architecture(s) $\rightarrow$ lock in $N_{\mathrm{low}}$, $N_{\mathrm{high}}$, $N_{\mathrm{val}}$, and $N_{\mathrm{test}}$.

## 6. Process candidates

| Construction | Process | Prefix length |
|---|---|---:|
| Anchored | CpG island | 16 |
| Anchored | Gaussian regime switching | 128 |
| Anchored | Mess3 | 32 |
| Static   | Gaussian mean sep 0.5 | 8 |
| Static   | Gaussian dynamics-only | 8 |


**Static setup.** Test a wider range of Mess3 and Gaussian process configurations.

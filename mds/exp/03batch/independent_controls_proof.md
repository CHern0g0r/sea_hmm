Under the log score, the SEA decomposition for a fixed observed prefix $x$ is:


$$\mathbb{E}_{\Theta}\big[R(p_x, q_{x, \Theta})\big] = \underbrace{\sum_{z \in \mathcal{Z}} p(z \mid x)\, H(p_z)}_{R_{\mathrm{res}}(x)} \;+\; \underbrace{\sum_{z \in \mathcal{Z}} p(z \mid x)\, D_{\mathrm{KL}}(p_z \,\Vert{}\, p_x)}_{R_{\mathrm{spec}}(x)} \;+\; \underbrace{\mathbb{E}_{\Theta}\big[D_{\mathrm{KL}}(p_x \,\Vert{}\, q_{x, \Theta})\big]}_{R_{\mathrm{exc}}(x)}$$


where $R(p_x,q)$ is the oracle cross-entropy, $p_z(\cdot) = p(y \mid z)$, and $p_x(\cdot) = \sum_z p(z \mid x) p_z(\cdot)$. Here $R_{\mathrm{exc}}$ is the average member excess risk, denoted $\bar R_{\mathrm{exc}}$ in [Experiment 5](../02batch/02batch_exp_09_12.md). Because $p_z$ and $p(z \mid x)$ appear in multiple terms simultaneously, naive parameter changes usually move two components at once. Achieving **orthogonal control** requires exploiting specific algebraic invariances in these three equations.

---

## 1. Controlling $R_{\mathrm{res}}$ Independently: Iso-Divergence Class Splitting

### Why a Naive Temperature Sweep Fails

If you scale the logits of $p(y \mid z)$ by temperature $\tau$—i.e., $p_\tau(y \mid z) \propto p(y \mid z)^{1/\tau}$—raising $\tau$ flattens every row $p_\tau(\cdot \mid z)$ toward the uniform distribution. This increases $H(p_z)$ ($R_{\mathrm{res}} \uparrow$), **but** it also pulls all rows $p_\tau(\cdot \mid z)$ closer to one another and to their mixture $p_{\tau, x}$, which collapses $D_{\mathrm{KL}}(p_z \Vert{} p_x) \to 0$ ($R_{\mathrm{spec}} \downarrow$). Temperature therefore trades specification uncertainty for residual uncertainty instead of isolating $R_{\mathrm{res}}$.

### What Is Changed

Start with a fixed base target matrix $P_0(y \mid z)$ over $C$ base classes $\mathcal{Y}_0 = \{1, \dots, C\}$. Replace each base class $c$ with $m$ sub-classes $(c, 1), \dots, (c, m)$ drawn according to a **state-independent** splitting distribution $r(j)$:


$$p_{\text{split}}\big(Y = (c, j) \mid Z = z\big) = p_0(c \mid z) \cdot r(j), \qquad \sum_{j=1}^m r(j) = 1$$

You can implement this in two ways:

* **Discrete $m$-way uniform split:** Set $r(j) = 1/m$ for $m \in \{1, 2, 4, 8\}$ (expanding the label space to $mC$ classes).
* **Continuous fixed-dimension split (recommended for neural nets):** Fix $m = 2$ (so the classifier output dimension stays fixed at $2C$ across the whole sweep) and sweep a single scalar $\rho \in [0, 0.5]$ with $r_\rho = (1 - \rho, \rho)$. When $\rho = 0$, sub-class $(c, 1)$ has zero probability; when $\rho = 0.5$, each class is split 50/50.

### Why It Works (Exact Proof of Invariance)

1. **Marginal factorization:** Because $r(j)$ does not depend on $z$, it factors straight out of the marginal predictive distribution $p_x$:

$$p_x^{\text{split}}(c, j) = \sum_{z \in \mathcal{Z}} p(z \mid x)\, p_0(c \mid z)\, r(j) = r(j) \sum_{z \in \mathcal{Z}} p(z \mid x)\, p_0(c \mid z) = p_{0, x}(c)\, r(j)$$


2. **Exact shift in $R_{\mathrm{res}}(x)$:** For every state $z$, the entropy of a product distribution is the sum of entropies:

$$H(p_z^{\text{split}}) = -\sum_{c=1}^C \sum_{j=1}^m p_0(c \mid z) r(j)\big[\log p_0(c \mid z) + \log r(j)\big] = H(p_{0, z}) + H(r)$$



Taking the expectation over $p(z \mid x)$ shifts $R_{\mathrm{res}}(x)$ by an exact constant:

$$R_{\mathrm{res}}^{\text{split}}(x) = R_{\mathrm{res}}^{(0)}(x) + H(r)$$



(which equals $+\log m$ for the uniform $m$-way split, or $+H_b(\rho) \in [0, \log 2]$ continuously for the 2-way split).
3. **Exact invariance of $R_{\mathrm{spec}}(x)$:** Inside the KL divergence, $r(j)$ cancels identically in the log ratio and sums to $1$ outside:

$$D_{\mathrm{KL}}\big(p_z^{\text{split}} \,\Vert{}\, p_x^{\text{split}}\big) = \sum_{c=1}^C \sum_{j=1}^m p_0(c \mid z) r(j) \log \frac{p_0(c \mid z)\,\cancel{r(j)}}{p_{0, x}(c)\,\cancel{r(j)}} = D_{\mathrm{KL}}(p_{0, z} \,\Vert{}\, p_{0, x})$$



Therefore, **$R_{\mathrm{spec}}^{\text{split}}(x) = R_{\mathrm{spec}}^{(0)}(x)$ identically for every prefix $x$**.
4. **Effect on $R_{\mathrm{exc}}(x)$.** For a fixed coarse predictor $q_0$, use $q_{\mathrm{split}}(c,j\mid x)=q_0(c\mid x)r(j)$. The common factor cancels in $D_{\mathrm{KL}}(p_x^{\mathrm{split}}\Vert q_x^{\mathrm{split}})$, which equals the coarse prediction's KL for every prefix. The same argument applies to the ensemble mean. A classifier that learns the split freely from labels can introduce an additional estimation error. Use the high-data sweep to measure that error.

---

## 2. Controlling $R_{\mathrm{spec}}$ Independently: Observation Channel Sweep with an Iso-Entropic Head

### Why Changing the HMM Alone Can Leak into $R_{\mathrm{res}}$

Because $R_{\mathrm{res}}(x) = \sum_z p(z \mid x) H(p_z)$, any change to the HMM that alters the posterior $p(z \mid x)$ will also change $R_{\mathrm{res}}(x)$ **whenever different states have different target entropies** $H(p_{z_1}) \neq H(p_{z_2})$.

### Required Precondition: Iso-Entropic $p(y \mid z)$

Construct the rows of $P_{Y \mid Z}$ so that every state $z \in \mathcal{Z}$ has the **exact same entropy** $H(p_z) = c_0$. The simplest way is to make the rows cyclic permutations of a single base vector—for example, with 3 states and 3 classes:


$$P_{Y \mid Z} = \begin{pmatrix} 0.80 & 0.10 & 0.10 \\ 0.10 & 0.80 & 0.10 \\ 0.10 & 0.10 & 0.80 \end{pmatrix}$$


Every row has identical entropy $c_0 = H(0.8, 0.1, 0.1) \approx 0.639\text{ nats}$. Now, for *any* posterior $p(z \mid x)$ whatsoever:


$$R_{\mathrm{res}}(x) = \sum_{z \in \mathcal{Z}} p(z \mid x)\, c_0 = c_0 \sum_{z \in \mathcal{Z}} p(z \mid x) = c_0$$


This mathematically locks $R_{\mathrm{res}}(x)$ to a constant independent of both $x$ and the HMM parameters.

### What Is Changed

With $P_{Y \mid Z}$ and the stationary state prior $\pi(z)$ frozen, vary how much information the observed sequence $X$ carries about $Z$:

* **Anchored Mess3.** Sweep emission purity $\alpha \in [1/3, 0.98]$ with each off-diagonal transition probability fixed at $0.05$. As an alternative, interpolate from a chosen clean emission matrix $B$ to the uniform matrix $U$ via $B_\epsilon = (1 - \epsilon) B + \epsilon U$ for $\epsilon \in [0, 1]$.


* **Static Gaussian switching.** In the [mean-separated mixture](../../../cfg/process/base/static_gaussian_mean_separated.yaml), multiply the second-coordinate component offsets $(-0.5,0,0.5)$ by $s \in [0,3]$. Hold the transitions, switching-coordinate means, and both emission variances fixed. At $s=0$ all components have the same observation law.
* **Alternative using prefix length.** Freeze the HMM and sweep the observed prefix length $t \in \{1, 2, 4, 8, 16, 32, 64\}$ for a static case or for an anchored case with fixed anchor displacement.



### Why It Works

1. **Likelihood ratio attenuation controls $p(z \mid x)$:** Increasing emission overlap (lowering $\alpha$, raising $\epsilon$, or shrinking $\Delta\mu/\sigma$) drives the per-step likelihood ratios $\frac{p(x_t \mid z_i)}{p(x_t \mid z_j)} \to 1$. This moves the posterior $p(z \mid x)$ smoothly between two extremes:


* **Identifiable intent.** If the sequence identifies $Z$, then $p(z \mid x)$ concentrates at $\delta_{z^*}$, $p_x \to p_{z^*}$, and $R_{\mathrm{spec}}(x) \to 0$. Measure the informative endpoint for the actual channel and prefix length. For a future anchor, even perfect observation of the prefix leaves the subsequent state transitions uncertain.
* **Complete observation overlap.** The posterior equals the stationary anchor-state prior or the static component prior $\pi(z)$. Then $p_x = \bar{p}_Y = \sum_z \pi(z) p_z$ and $R_{\mathrm{spec}}(x) = I(Y; Z) = H(\bar{p}_Y) - c_0$.




2. **Strict invariance of $R_{\mathrm{res}}(x)$:** Because $H(p_z) = c_0$ for all $z$, $R_{\mathrm{res}}(x) = c_0$ never moves regardless of how diffuse or concentrated $p(z \mid x)$ becomes.
3. **Effect on $R_{\mathrm{exc}}(x)$.** The observation channel can change the difficulty of learning $p_x$. Train at $N=100\text{k}$ and measure both oracle excess risks across the curve.

---

## 3. Controlling $R_{\mathrm{exc}}$ Independently: Estimation & Training Quality Sweep

### What Is Changed

Freeze the entire data-generating process $(\pi, A, B, P_{Y \mid Z})$, the context length $t$, and the evaluation test set $\{x^{(i)}\}$. Vary **only** the learning regime of the predictor $q(y \mid x, \theta)$:

* **Dataset size sweep (primary):** Train ensembles on nested subsets of size $N \in \{200, 1\text{k}, 5\text{k}, 25\text{k}, 100\text{k}\}$.
* **Training checkpoint sweep (secondary, faster):** Fix $N$ and evaluate saved checkpoints at epochs $e \in \{1, 2, 5, 10, 25, 50\}$.
* **Capacity / regularization sweep (optional):** Vary hidden width or weight decay while keeping the data fixed.

### Why It Works

1. **Strict mathematical invariance of oracle $R_{\mathrm{res}}$ and $R_{\mathrm{spec}}$:** Neither $R_{\mathrm{res}}(x) = \mathbb{E}_{Z \mid x}[H(p_Z)]$ nor $R_{\mathrm{spec}}(x) = \mathbb{E}_{Z \mid x}[D_{\mathrm{KL}}(p_Z \Vert{} p_x)]$ depends on the trained predictor $q_\theta$ or its parameter posterior $\pi(\theta \mid \mathcal{D})$. They are properties solely of the true process $p(x, z, y)$, so $\Delta R_{\mathrm{res}}(x) = \Delta R_{\mathrm{spec}}(x) = 0$ to machine precision for every test prefix $x$.


2. **Measure both oracle excess risks and BALD.** With $\bar q_x=\mathbb E_\Theta[q_{x,\Theta}]$, the exact difference between average member and ensemble excess risk is

$$
\bar R_{\mathrm{exc}}(x) - D_{\mathrm{KL}}(p_x\Vert\bar q_x)
= \sum_y p_x(y)\big[\log\bar q_x(y)-\mathbb E_\Theta\log q_{x,\Theta}(y)\big].
$$

The right-hand side is a Jensen gap weighted by $p_x$. Report BALD separately as $\mathbb E_\Theta[D_{\mathrm{KL}}(q_{x,\Theta}\Vert\bar q_x)]$. Test how the two oracle risks and BALD respond to training size and checkpoints.

3. **Empirical clarification.** A plug-in estimate $\hat L(x;k)$ can fluctuate when the predictor misestimates the target distribution at the prefix or its continuation. Experiment 7 establishes the oracle invariances, and Experiment 8 tests when the learned clarification estimates become reliable.

---

## Summary of Mechanisms and Guardrails

| Target | Exact Parameter Varied | Mathematical Invariance Guarantee | Practical Guardrail for Clean Orthogonality |
| --- | --- | --- | --- |
| **$R_{\mathrm{res}}$** | Split weight $\rho \in [0, 0.5]$ in $p(c, j \mid z) = p_0(c \mid z) r_\rho(j)$ | $\Delta R_{\mathrm{spec}} = 0$ and $\Delta R_{\mathrm{res}} = H_b(\rho)$. The predictor with the same split factor also preserves excess risk. | Keep $m=2$ and measure excess risk for the learned $2C$-output head. |
| **$R_{\mathrm{spec}}$** | Emission purity $\alpha$ / noise $\epsilon$ / component offset scale $s$ (or prefix length $t$) | Iso-entropic rows $H(p_z) = c_0$ force $R_{\mathrm{res}}(x) = c_0$ for any $p(z \mid x)$ | Verify equal target-row entropies and measure excess risk at each sweep point. |
| **$R_{\mathrm{exc}}$** | Training size $N$ (or training epoch $e$) | Oracle $R_{\mathrm{res}}$ and $R_{\mathrm{spec}}$ are independent of $q_\theta$, so $\Delta R_{\mathrm{res}} = \Delta R_{\mathrm{spec}} = 0$ | Use nested training subsets and a fixed test set $\{x^{(i)}\}$ across all $N$ |

Would you like a short Python/PyTorch snippet implementing the iso-entropic head and the continuous 2-way iso-divergence class split so you can plug them directly into your existing Mess3 and Gaussian HMM pipeline?

# Experiment 2b — Variable-length training and clarification

**Nils SLURM array `102425`** · 4 December 2026 · suite `exp2b-v1`.

Variable-length training lowered pooled test loss by **0.036 nats** at $N=100$ and **0.059 nats** at $N=100{,}000$. The largest gains were at lengths between the two views used in Experiment 2. At high data, the learned clarification gains generally followed the finite-horizon HMM curves and still left a gap to total specification uncertainty.

## Evaluation loss versus fixed-length training

Experiment 2 trained on two fixed views, the prefix of length $t$ and its extension to $t+k$. Exp2b kept the same trajectories, targets, anchors, model settings, and ensemble seeds. It drew one uniform lookahead $h\in\{0,\ldots,k\}$ per training episode each epoch, so each update used one view per episode. The comparison reflects that change in both length coverage and number of views.

I replayed all 120 saved member checkpoints from the two experiments on the same 1,024 held-out trajectories per process, truncating each trajectory at every $t+h$. The primary evaluation loss is oracle-expected NLL, $H(p_h)+D_{\mathrm{KL}}(p_h\Vert q_h)$, where $p_h$ is the exact HMM target posterior at that input and $q_h$ is the arithmetic mean of the three member predictions. This removes sampling noise from the evaluation labels. The report data also include sampled-label NLL and member 0 scores. Each process–architecture pair contributes equally to the pooled loss, with equal weight per horizon within each pair. All losses are in nats. [Experiment 2 setup](exp02.md#setup) · [exp2b runner](../../../src/sea_hmm/experiments/exp2b.py)

**Pooled expected evaluation NLL, Exp2 → exp2b.**

| Training size | Prefix $h=0$ | Intermediate $1\le h<k$ | Full extension $h=k$ | All horizons |
|---:|---:|---:|---:|---:|
| 100 | 1.1376 → 1.1367 | 1.1044 → 1.0663 | 1.0977 → 1.0714 | 1.1055 → 1.0690 |
| 100,000 | 1.0392 → 1.0401 | 0.8173 → 0.7468 | 0.6926 → 0.6750 | 0.8244 → 0.7650 |

Averaged across the horizon grid, exp2b improved 9 of 10 cells at $N=100$ and 6 of 10 at $N=100{,}000$. At high data, pooled LSTM loss fell from **0.8811 to 0.7627**, with large improvements on CpG, anchored Gaussian, and Mess3. The high-data Transformer average changed from 0.7678 to 0.7673. The large Mess3 LSTM gain includes a change in member fit. Two Exp2 members had markedly higher validation loss than their peer, while all three exp2b members reached similar validation losses under the variable-length objective.

Prefix-only loss was nearly unchanged in the pooled comparison. Sampled-label NLL averaged over all horizons fell from 1.1149 to 1.0824 at $N=100$ and from 0.8316 to 0.7740 at $N=100{,}000$, consistent with the expected-loss comparison.

**Mean expected evaluation NLL across all horizons, Exp2 → exp2b.**

| Process | Model | $N=100$ | $N=100{,}000$ |
|---|---|---:|---:|
| Anchored CpG | LSTM | 1.8836 → 1.8827 | 1.3406 → 1.0344 |
| Anchored CpG | Transformer | 1.8869 → 1.8858 | 1.0454 → 1.0457 |
| Anchored Gaussian | LSTM | 0.5750 → 0.5701 | 0.5862 → 0.4857 |
| Anchored Gaussian | Transformer | 0.6812 → 0.6809 | 0.4859 → 0.4871 |
| Anchored Mess3 | LSTM | 1.0848 → 1.0144 | 0.8917 → 0.7071 |
| Anchored Mess3 | Transformer | 1.0644 → 0.8025 | 0.7096 → 0.7101 |
| Dynamics-only Gaussian | LSTM | 1.1002 → 1.0999 | 0.8675 → 0.8673 |
| Dynamics-only Gaussian | Transformer | 1.0455 → 1.0239 | 0.8764 → 0.8716 |
| Mean-separated Gaussian | LSTM | 0.9253 → 0.9292 | 0.7196 → 0.7190 |
| Mean-separated Gaussian | Transformer | 0.8079 → 0.8010 | 0.7216 → 0.7219 |

## Does the lower bound reach total specification uncertainty?

At the tested maximum lookahead, every mean learned curve still has a gap to total specification uncertainty. At $N=100{,}000$, the within-member gain tracks the **finite-horizon HMM gain** with a mean per-prefix absolute error of **0.0125 nats** across the ten cells, down from **0.2999 nats** at $N=100$. The oracle gain uses the same 1,024 base prefixes and 128 conditional suffixes per prefix as exp2b, truncating the same suffixes at each horizon. The total $R_{\mathrm{spec}}(x)=I(Y;Z\mid x)$ is exact for the base prefix.

| Process | Maximum $k$ | Exact $R_{\mathrm{spec}}$ (nats) | HMM gain at $k$ (nats) | HMM recovery | Learned recovery, LSTM / Transformer at 100,000 |
|---|---:|---:|---:|---:|---:|
| Anchored CpG | 8 | 1.0583 | 0.9554 | 90.3% | 90.5% / 90.5% |
| Anchored Gaussian | 16 | 0.1841 | 0.1563 | 84.9% | 86.1% / 92.0% |
| Anchored Mess3 | 32 | 0.2806 | 0.2187 | 77.9% | 77.3% / 79.4% |
| Dynamics-only Gaussian | 32 | 0.4743 | 0.2267 | 47.8% | 47.3% / 41.2% |
| Mean-separated Gaussian | 32 | 0.3496 | 0.2563 | 73.3% | 71.6% / 65.0% |

The HMM reaches 95% of its **measured gain at $k$** by $h=2$ for CpG, $h=6$ for anchored Gaussian, and $h=4$ for Mess3. The two static Gaussians reach that mark at $h=30$ and $h=29$, respectively, so their curves are still gaining near the edge of the sweep. Dynamics-only Gaussian leaves a **0.2476-nat** gap even for the HMM. Experiment 1 documents a positive limiting gap for the anchored cases, while exp2b measures the static mixtures only through $h=32$. [Experiment 1 convergence](exp01.md#convergence-across-processes)

The learned gain can depart from the oracle curve even with ample training data. Mean within-member gain dipped between some consecutive horizons in five of ten high-data cells. At $h=k$, it exceeded total specification uncertainty on **378 of 10,240** high-data cell–prefix scores. In anchored Gaussian, the high-data Transformer recovered 92.0% of the total on average, compared with the HMM’s 84.9% at the same horizon. Its higher recovery overstates how much the continuation actually reveals.

## Specification, residual, and epistemic components

Each figure shows exp2b at $N=100$ and $N=100{,}000$. All plotted curves are means.

- **Specification.** The learned curve is the within-member gain $\widehat L^{(1)}$. The dashed HMM curve gives the finite-horizon gain and the dotted line gives total specification uncertainty at the base prefix.
- **Residual.** The learned effective residual averages $H(q_m(Y\mid x_{t+h}))$ across members and the 1,024 realized test trajectories. The dashed HMM curve averages the exact $H(p_h)$ on those same inputs. In expectation this equals the true residual plus the specification uncertainty still unresolved at horizon $h$. The dotted line is the exact residual $\mathbb E_{Z\mid x}H(Y\mid Z)$, which is constant within each process because its target-head rows have equal entropy.
- **Epistemic.** On a matched deterministic panel of 64 prefixes and 16 of the original conditional rollouts per prefix, each member first averages its predictions across rollouts. The solid curve measures disagreement among these member forecasts. The dashed curve is the oracle-relative excess risk $D_{\mathrm{KL}}(p_x\Vert\bar q_h)$ of their mean forecast for the original prefix. The dotted sampling control replaces the learned predictions with exact HMM posteriors on the same 16 rollouts, showing the error introduced by finite Monte Carlo averaging itself.

At $h=k$, the mean absolute difference between effective residual and finite-horizon HMM entropy fell from **0.3452 nats** at $N=100$ to **0.0176 nats** at $N=100{,}000$, averaging across the ten cells. For the high-data dynamics-only LSTM, effective residual was 0.780 nats, close to the finite-horizon HMM entropy of 0.771 nats. The exact residual was 0.527 nats. Most of the remaining uncertainty is specification uncertainty that 32 tokens leave unresolved.

On the matched rollout panel at $h=k$, mean disagreement and oracle-relative excess risk were **0.00369 and 0.0913 nats** at $N=100$. For dynamics-only Gaussian, the low-data LSTM had disagreement of 0.00021 nats and excess risk of 0.118 nats, an example of members agreeing while sharing substantial predictive error. At $N=100{,}000$, those pooled quantities were 0.00025 and 0.0295 nats. The HMM-only sampling control averaged 0.0277 nats at the same horizon, close to the measured high-data excess risk. The long-horizon excess-risk curve is therefore sensitive to the number of rollouts.

![Anchored CpG. Mean specification gain, effective residual, and epistemic estimates with HMM references at both training sizes.](figures/exp02b-anchored-cpg.png)

![Anchored Gaussian. Mean specification gain, effective residual, and epistemic estimates with HMM references at both training sizes.](figures/exp02b-anchored-gaussian.png)

![Anchored Mess3. Mean specification gain, effective residual, and epistemic estimates with HMM references at both training sizes.](figures/exp02b-anchored-mess3.png)

![Dynamics-only Gaussian. Mean specification gain, effective residual, and epistemic estimates with HMM references at both training sizes.](figures/exp02b-static-gaussian-dynamics-only.png)

![Mean-separated Gaussian. Mean specification gain, effective residual, and epistemic estimates with HMM references at both training sizes.](figures/exp02b-static-gaussian-mean-separated.png)

## Does learned gain preserve the ranking by specification uncertainty?

I ranked the 1,024 shared test prefixes separately for every process, architecture, training size, and available lookahead. The reference is exact total $R_{\mathrm{spec}}(x)$ at the base prefix. Each learned estimator ranks those same prefixes using its finite-horizon gain. I computed Spearman $\rho$ with average ranks for ties and Kendall $\tau_b$ after rounding the scores to ten decimal places in nats. Correlations at $h=0$ are undefined because every gain is zero. Exp02 contributes its configured maximum lookahead $k$, including the intermediate training sizes where single-model scores are available. Exp02b contributes every horizon through $k$ at the two endpoint training sizes. [Full rank results](exp02b-rank-correlations.csv) · [All 80 paired comparisons at $k$](exp02b-rank-at-k.csv)

### Exp02 versus exp02b at maximum lookahead

The table averages the ten process–architecture correlations at each training size. Each cell shows **Exp02 → exp02b** on the same test prefixes.

| Estimator | $N=100$ Spearman | $N=100$ Kendall | $N=100{,}000$ Spearman | $N=100{,}000$ Kendall |
|---|---:|---:|---:|---:|
| Direct | 0.200 → 0.221 | 0.141 → 0.153 | 0.659 → 0.571 | 0.538 → 0.460 |
| Self-consistent | 0.242 → 0.334 | 0.184 → 0.253 | 0.640 → 0.571 | 0.513 → 0.459 |
| Within-member ensemble | 0.246 → 0.351 | 0.190 → 0.264 | 0.657 → 0.570 | 0.523 → 0.459 |
| Marginal ensemble | 0.253 → 0.354 | 0.195 → 0.266 | 0.647 → 0.567 | 0.515 → 0.457 |

At $N=100$, the within-member estimator improved on both metrics in **7 of 10** cells. The largest Spearman improvement came from the Mess3 Transformer, from **0.304 to 0.709**. At $N=100{,}000$, the mean within-member correlation fell, largely because of CpG. Across the other eight cells, mean Spearman moved from **0.832 to 0.828**, and mean Kendall $\tau_b$ from **0.663 to 0.658**.

**Within-member ensemble by process and model.** The entries give $\rho$ and $\tau_b$ separately for the two training sizes.

| Process | Model | $N=100$ Spearman | $N=100$ Kendall | $N=100{,}000$ Spearman | $N=100{,}000$ Kendall |
|---|---|---:|---:|---:|---:|
| Anchored CpG | LSTM | -0.174 → 0.118 | -0.117 → 0.077 | -0.387 → -0.262 | -0.276 → -0.199 |
| Anchored CpG | Transformer | -0.195 → -0.140 | -0.130 → -0.092 | 0.296 → -0.661 | 0.202 → -0.472 |
| Anchored Gaussian | LSTM | 0.586 → 0.606 | 0.425 → 0.441 | 0.690 → 0.684 | 0.517 → 0.512 |
| Anchored Gaussian | Transformer | 0.452 → 0.451 | 0.315 → 0.314 | 0.707 → 0.710 | 0.531 → 0.534 |
| Anchored Mess3 | LSTM | -0.041 → 0.036 | -0.027 → 0.024 | 0.778 → 0.774 | 0.591 → 0.588 |
| Anchored Mess3 | Transformer | 0.304 → 0.709 | 0.207 → 0.520 | 0.794 → 0.797 | 0.607 → 0.608 |
| Dynamics-only Gaussian | LSTM | -0.022 → -0.026 | -0.010 → -0.015 | 0.891 → 0.890 | 0.712 → 0.709 |
| Dynamics-only Gaussian | Transformer | -0.024 → 0.033 | -0.008 → 0.019 | 0.894 → 0.863 | 0.716 → 0.676 |
| Mean-separated Gaussian | LSTM | 0.622 → 0.788 | 0.442 → 0.580 | 0.953 → 0.954 | 0.820 → 0.822 |
| Mean-separated Gaussian | Transformer | 0.949 → 0.934 | 0.803 → 0.773 | 0.951 → 0.950 | 0.815 → 0.813 |

### How rank agreement changes with lookahead

- **Anchored CpG.** At $N=100{,}000$, the within-member ranks agreed with the oracle at one token ($\rho=0.818$ for the LSTM and $0.750$ for the Transformer). At two tokens, when the anchor becomes visible, the correlations reversed to $-0.835$ and $-0.647$. The HMM's own finite-horizon gain also reversed, reaching $\rho=-0.971$ at two tokens. By $k=8$, the learned mean gains recover about 90% of total specification uncertainty, while both learned rank correlations remain negative. A close mean gain can coexist with a reversed ordering.
- **Anchored Gaussian and Mess3.** At high data, the within-member estimator ranked prefixes best at $h=1$ for both architectures. At $k$, $\rho$ remained between $0.684$ and $0.797$ across the four cells.
- **Static Gaussians.** At high data, the dynamics-only within-member rank improved with horizon, reaching $\rho=0.890$ for the LSTM and $0.863$ for the Transformer at $k=32$. The mean-separated mixture already ranked well at one token and reached $0.954$ and $0.950$ at $k$.

The dotted line in each plot ranks prefixes by the HMM's finite-horizon gain, estimated using the saved 128 matched rollouts. Its correlation with total specification uncertainty shows how the choice of lookahead changes the ranking even with oracle target predictions. The comparison is descriptive for these shared test cohorts and fitted members.

![Exp02b CpG rank correlations by lookahead, training size, architecture, and estimator.](figures/exp02b-rank-anchored-cpg.png)

![Exp02b anchored Gaussian rank correlations by lookahead, training size, architecture, and estimator.](figures/exp02b-rank-anchored-gaussian.png)

![Exp02b anchored Mess3 rank correlations by lookahead, training size, architecture, and estimator.](figures/exp02b-rank-anchored-mess3.png)

![Exp02b dynamics-only Gaussian rank correlations by lookahead, training size, architecture, and estimator.](figures/exp02b-rank-static-gaussian-dynamics-only.png)

![Exp02b mean-separated Gaussian rank correlations by lookahead, training size, architecture, and estimator.](figures/exp02b-rank-static-gaussian-mean-separated.png)

## Run record and data

All five array tasks exited with code 0. Exp2b contains 20 cells, 60 checkpoints, and 512,000 prefix–horizon scores. The run used project commit `b73b434edd2c263af22ff47ab9a73cf92702b1bc`. The canonical suite is `/shared/home/fedor.chernogorskii/agent/art/sea_hmm/sea-hmm-exp2b/suites/exp2b-v1`. The local copy under `runs/exp02b/exp2b-v1/` includes the suite summary, full-horizon scores, paired endpoint comparisons, and the inference-only analysis scripts. The matched loss and component table is `report_analysis/checkpoint_comparison.csv`. The study uses one fixed held-out cohort per process and three member initializations per cell, so the small loss differences describe these runs.

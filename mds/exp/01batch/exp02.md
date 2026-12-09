# Experiment 2 — Learned clarification and epistemic error

**Nils SLURM array `101509`** · 3 December 2026 · suite `exp2-101446`.

Prefix excess risk fell at every increase in training-set size for all ten process–architecture pairs. The self-consistent estimator eliminated negative gains and reduced overshoots from **1,448 to 406** across the full comparison. Overshoots still occurred for both estimators at the largest training size. The within-member ensemble estimator had lower mean absolute error against specification uncertainty in every endpoint cell. The mean difference between the ensemble estimators grew at high data, driven by the anchored Mess3 LSTM.

## Setup

Each of the five base processes used its configured prefix length $t$, lookahead $k$, and noisy target head. Both base predictors, a four-layer LSTM and a four-layer Transformer, trained at $N\in\{100,1{,}000,10{,}000,100{,}000\}$. For each process, the training sets were nested and shared across architectures. Validation and test each used 1,024 separate episodes. Each predictor trained on the prefix and extended view with the same sampled label. The best checkpoint was selected by validation negative log-likelihood, with a cap of 100 epochs and early-stopping patience of 10.

| Process | $t$ | $k$ | Mean exact $R_{\mathrm{spec}}$ (nats) |
|---|---:|---:|---:|
| Anchored CpG | 16 | 8 | 1.0583 |
| Anchored Gaussian | 128 | 16 | 0.1841 |
| Anchored Mess3 | 32 | 32 | 0.2806 |
| Static Gaussian, dynamics-only | 8 | 32 | 0.4743 |
| Static Gaussian, mean-separated | 8 | 32 | 0.3496 |

For each test prefix $x$, the HMM supplied the exact target posterior $p_x=p(Y\mid x)$ and specification uncertainty $R_{\mathrm{spec}}(x)=I(Y;Z\mid x)$. It also supplied 128 conditional continuations, shared across architectures, training sizes, and ensemble members within each process. Let $q_x=q(Y\mid x)$, let $q_j$ be the prediction on continuation $j$, and let $\bar q=K^{-1}\sum_j q_j$. The single-model comparison uses member 0 and estimates gain in two ways.

$$
\widehat L_{\mathrm{direct}}=H(q_x)-\frac1K\sum_j H(q_j),
\qquad
\widehat L_{\mathrm{SC}}=H(\bar q)-\frac1K\sum_j H(q_j).
$$

The self-consistent gain equals the sample mean of $D_{\mathrm{KL}}(q_j\Vert\bar q)$, which gives its nonnegativity. A negative is a gain below $-10^{-10}$ nats. An overshoot is a gain more than $10^{-10}$ nats above the exact $R_{\mathrm{spec}}(x)$. Prefix excess risk is $D_{\mathrm{KL}}(p_x\Vert q_x)$, which measures the direct predictor's error on the unextended prefix. [Batch plan](../01batch_exp_30_11.md) · [Process configs](../../../cfg/process/base) · [Model configs](../../../cfg/models/base) · [Runner](../../../src/sea_hmm/experiments/exp2.py)

## Single-model estimates

Each row pools 10,240 cell–prefix scores with equal weight across the ten cells at that training size. Overshoot severity is the mean excess among flagged scores for that estimator. All risk and severity entries are in nats.

| Training size $N$ | Mean prefix excess risk | Negative, direct | Negative, self-consistent | Overshoot, direct | Overshoot, self-consistent | Mean overshoot, direct / self-consistent |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.11325 | 46.27% | 0 | 0.17% | 0.09% | 0.0169 / 0.0078 |
| 1,000 | 0.03636 | 19.22% | 0 | 2.97% | 1.22% | 0.0242 / 0.0101 |
| 10,000 | 0.01247 | 5.56% | 0 | 6.20% | 0.91% | 0.0113 / 0.0068 |
| 100,000 | 0.00217 | 0.01% | 0 | 4.80% | 1.75% | 0.0099 / 0.0076 |

Direct gains were negative on 4,738 scores at $N=100$, including all 1,024 CpG Transformer scores. At $N=100{,}000$, the sole negative came from the dynamics-only Transformer. Pooled overshoot rates were lowest at $N=100$, when mean estimated gains were also smallest (−0.0040 nats direct and 0.0315 nats self-consistent). As the predictors learned larger gains, overshoots became more frequent even as prefix excess risk fell. The direct rate peaked at $N=10{,}000$ and the self-consistent rate peaked at $N=100{,}000$.

Self-consistency lowered the pooled overshoot rate at every $N$ and lowered the mean excess among violations. The effect varied by cell and prefix. At $N=100{,}000$, 479 scores overshot with the direct estimator alone, 166 with the self-consistent estimator alone, and 13 with both. The anchored Gaussian LSTM had 59 direct overshoots and 71 self-consistent overshoots at that size. The largest direct excess across all sizes was 0.159 nats, and the largest self-consistent excess was 0.036 nats.

**Mean prefix excess risk by process and architecture (nats)**

| Process | Model | $N=100$ | $N=1{,}000$ | $N=10{,}000$ | $N=100{,}000$ |
|---|---|---:|---:|---:|---:|
| Anchored CpG | LSTM | 0.16194 | 0.05141 | 0.00493 | 0.00182 |
| Anchored CpG | Transformer | 0.11100 | 0.03218 | 0.01079 | 0.00594 |
| Anchored Gaussian | LSTM | 0.08554 | 0.06718 | 0.06256 | 0.00086 |
| Anchored Gaussian | Transformer | 0.08603 | 0.01327 | 0.00279 | 0.00142 |
| Anchored Mess3 | LSTM | 0.16168 | 0.07340 | 0.00343 | 0.00107 |
| Anchored Mess3 | Transformer | 0.17247 | 0.01012 | 0.00642 | 0.00222 |
| Dynamics-only Gaussian | LSTM | 0.09822 | 0.02669 | 0.00515 | 0.00123 |
| Dynamics-only Gaussian | Transformer | 0.07775 | 0.04737 | 0.02068 | 0.00442 |
| Mean-separated Gaussian | LSTM | 0.11316 | 0.02364 | 0.00308 | 0.00150 |
| Mean-separated Gaussian | Transformer | 0.06475 | 0.01839 | 0.00485 | 0.00127 |

The mean excess risk fell about 52-fold. At $N=100{,}000$, the mean self-consistent gain ranged from **46.5–47.3%** of mean specification uncertainty for dynamics-only Gaussian to **90.2–90.8%** for CpG. For dynamics-only Gaussian, the learned gains of 0.221–0.224 nats are close to the 0.226-nat oracle gain at $k=32$ measured on a separate cohort in Experiment 1. The finite lookahead therefore accounts for much of the remaining gap to $R_{\mathrm{spec}}$ in that case. [Experiment 1 configured-lookahead oracle results](exp01.md#target-head-temperature-sweep)

## Ensemble estimates

At $N=100$ and $N=100{,}000$, three independently initialized members trained on the same data in each cell. The within-member estimator $\widehat L^{(1)}$ averages the three self-consistent gains. The marginal estimator $\widehat L^{(2)}$ averages the three predicted probabilities separately for each continuation before computing gain. Epistemic disagreement is the entropy of the predictive mixture at the rollout-implied prefix minus the mean entropy of the three rollout-implied member predictions.

The sampled joint distribution chooses the member $\Theta$ and continuation $W$ independently given $x$. Under that distribution, $\widehat L^{(1)}-\widehat L^{(2)}=I(Y;W\mid\Theta,x)-I(Y;W\mid x)=I(W;\Theta\mid Y,x)\geq 0$. All 20,480 endpoint cell–prefix scores satisfied the ordering.

| $N$ | Mean gap (nats) | Median cell gap (nats) | Mean epistemic disagreement (nats) | MAE vs. $R_{\mathrm{spec}}$, within / marginal (nats) | Overshoot, within / marginal |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.001679 | 0.000996 | 0.003079 | 0.44005 / 0.44173 | 0.21% / 0.18% |
| 100,000 | 0.006582 | 0.000844 | 0.004034 | 0.11868 / 0.12521 | 3.22% / 2.95% |

The within-member estimate had lower mean absolute error in all ten cells at both endpoints. It also overshot slightly more often in the pooled comparison. Proximity to $R_{\mathrm{spec}}$ includes the gap due to finite lookahead, and higher gain generally reduced absolute error in this run because most prefixes were below that reference.

| Process | Model | Mean gap at 100 (millinats) | Mean gap at 100,000 (millinats) | Epistemic disagreement at 100 / 100,000 (millinats) |
|---|---|---:|---:|---:|
| Anchored CpG | LSTM | 0.0001 | 0.259 | 13.027 / 0.068 |
| Anchored CpG | Transformer | 0.176 | 1.064 | 2.808 / 0.326 |
| Anchored Gaussian | LSTM | 1.693 | 1.221 | 1.115 / 0.303 |
| Anchored Gaussian | Transformer | 0.056 | 0.787 | 0.999 / 0.093 |
| Anchored Mess3 | LSTM | 0.309 | 55.667 | 0.177 / 38.629 |
| Anchored Mess3 | Transformer | 3.032 | 0.698 | 6.256 / 0.085 |
| Dynamics-only Gaussian | LSTM | 0.001 | 0.618 | 0.200 / 0.106 |
| Dynamics-only Gaussian | Transformer | 7.472 | 4.355 | 2.863 / 0.438 |
| Mean-separated Gaussian | LSTM | 2.365 | 0.253 | 0.784 / 0.041 |
| Mean-separated Gaussian | Transformer | 1.683 | 0.901 | 2.562 / 0.249 |

The gap decreased in five of ten pairs and epistemic disagreement decreased in nine. The high-data Mess3 LSTM accounted for **84.6%** of the total ensemble gap at that endpoint. Its best validation NLLs were 0.807, 1.050, and 1.050 nats across members, while the three Mess3 Transformers all reached about 0.807. This points to a substantial difference in fit across the LSTM members. Omitting that pair from both endpoints, mean gap fell from 0.001831 to 0.001128 nats and mean epistemic disagreement fell from 0.003401 to 0.000190 nats. The observed change depends on process and architecture. The experiment used one nested training cohort per process and three initializations at each endpoint, which limits claims about how these quantities scale across independent training runs.

## Run record and artifacts

All five tasks finished with exit code 0. The suite contains **40 complete cells, 80 best checkpoints, and 40,960 per-prefix score rows**. Six compatible cells were reused from the earlier submission. I regenerated the suite summary from the downloaded artifacts and reproduced the reported score means, violation counts, and conditional overshoot magnitudes from the per-prefix CSVs.

The process array used experiment commit `9d991ac8c3952ac32c27335daac99fd9a78caeef` and scripts commit `8097e1bdccf2b9a7f809a26e39b9b6d6c88026d7`. The canonical artifacts are under `/shared/home/fedor.chernogorskii/agent/art/sea_hmm/sea-hmm-exp2/suites/exp2-101446` on Nils. The local copy is under `runs/exp02/exp2-101446/`, with `summary.json` and the downloaded `cells/` tree. Each completed cell includes a resolved config, training history, checkpoints, metrics, and per-prefix scores.

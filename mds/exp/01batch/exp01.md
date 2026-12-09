# Experiment 1 — Convergence of the lookahead lower bound

**Nils Slurm job `101211`** · 3 December 2026 · completed in 6 min 57 s.

Anchored and static Mess3 show different convergence on the same prefixes. Anchored Mess3 recovers **46.55%** of specification uncertainty by about $k=8$, with a positive limiting gap. Static Mess3 recovers **62.05%** by $k=128$ and is still improving. Among the base processes, the mean-separated Gaussian mixture comes closest to full recovery at **99.13%**. All **120,000 exact per-prefix checks** passed. The follow-up [temperature sweep](#target-head-temperature-sweep) found that absolute gain falls to zero at the uniform target head, while the recovered fraction stays within 2.14 percentage points across the finite grid.

## Setup and estimators

The run swept $k\in\{1,2,4,8,16,32,64,128\}$ using five configured base processes and a dedicated anchored–static Mess3 pair. Each base process used 5,000 prefixes from its own generator and kept its configured prefix length, anchor, and noisy head. Each side of the dedicated pair scored the same 5,000 observed 32-token prefixes, with 2,500 drawn from each generator. The pair used a common three-way head with 85% probability on the matching label. Every arm also used an identity head, $Y=Z$, on the same prefixes and continuations.

| Case | Prefix length | Intent | Noisy head diagonal |
|---|---:|---|---:|
| Anchored CpG | 16 | State 2 tokens after the prefix | 0.85 |
| Anchored Gaussian | 128 | State 4 tokens after the prefix | 0.85 |
| Anchored Mess3, base | 32 | State 2 tokens after the prefix | 0.80 |
| Static Gaussian, mean-separated | 8 | HMM component | 0.85 |
| Static Gaussian, dynamics-only | 8 | HMM component | 0.85 |
| Anchored Mess3, shared-prefix pair | 32 | State at the last prefix token | 0.85 |
| Static Mess3, shared-prefix pair | 32 | HMM component | 0.85 |

For a fixed prefix $x$, let $W_k$ denote its next $k$ observations. Specification uncertainty is $R_{\mathrm{spec}}(x)=I(Y;Z\mid x)$, and the oracle gain is

$$
L(x;k)=\mathbb{E}_{W_k\mid x}\!\left[D_{\mathrm{KL}}\!\left(
p(Y\mid x,W_k)\;\|\;p(Y\mid x)\right)\right].
$$

The remaining gap $\Delta_k(x)=R_{\mathrm{spec}}(x)-L(x;k)$ is the expected target–intent mutual information after seeing the continuation. Under the identity head it becomes the expected posterior entropy of $Z$. Once the observed sequence reaches the anchor time, revealing the hidden endpoint state screens off later emissions. The expected target–intent information after revealing that endpoint provides a lower bound on $\Delta_\infty(x)$. The finite-horizon gap provides the upper bound.

The HMM posteriors were evaluated in float64. The discrete cases enumerated all suffixes at $k=1,2,4$. The remaining evaluations used 256 conditional rollouts per prefix, sharing the same sampled paths across horizons and heads. The random seed was 42. Reported 95% intervals are nominal normal intervals, stratified by prefix generator for the matched comparison. Recovery percentages are $\overline{L_k}/\overline{R_{\mathrm{spec}}}$, and information quantities are in nats. [Batch plan](../01batch_exp_30_11.md) · [Base configurations](../../../cfg/process/base) · [Oracle runner](../../../src/sea_hmm/selection/convergence.py)

## Convergence across processes

![Recovered specification uncertainty across all seven arms and the eight lookahead horizons](figures/exp01-convergence.png)

*Figure 1. The left panel shows the five base processes with their configured noisy heads. The right panel shows both heads for the dedicated Mess3 pair.*

| Case | Noisy recovery at 64 | Noisy recovery at 128 | Noisy gap at 128, nats (95% CI) | Identity recovery at 128 | Identity gap at 128, nats |
|---|---:|---:|---:|---:|---:|
| Anchored CpG | 94.65% | 94.74% | 0.0557 [0.0543, 0.0571] | 94.49% | 0.0871 |
| Anchored Gaussian | 84.49% | 84.49% | 0.0284 [0.0283, 0.0285] | 82.54% | 0.0887 |
| Anchored Mess3, base | 78.03% | 78.03% | 0.0618 [0.0616, 0.0620] | 76.52% | 0.1710 |
| Static Gaussian, mean-separated | 91.85% | 99.13% | 0.00300 [0.00295, 0.00305] | 99.02% | 0.0067 |
| Static Gaussian, dynamics-only | 69.24% | 88.38% | 0.0550 [0.0547, 0.0553] | 87.43% | 0.1165 |
| Anchored Mess3, shared-prefix pair | 46.55% | 46.55% | 0.0954 [0.0931, 0.0976] | 44.48% | 0.2079 |
| Static Mess3, shared-prefix pair | 48.49% | 62.05% | 0.0964 [0.0943, 0.0986] | 63.20% | 0.1882 |

The anchored Gaussian and base Mess3 were already close to their limiting recovery by $k=8$. CpG recovered **88.28% at $k=2$**, when the first extension containing its anchor became available. Its recovery then rose to 94.74%. At the cap, the CpG endpoint bracket for the noisy head was **[0.055649, 0.055669] nats**, leaving about **0.000020 nats** of possible additional mean gain at the point estimates. The anchored Gaussian and both anchored Mess3 runs had endpoint brackets whose bounds agreed to numerical precision at $k=128$.

The mean-separated Gaussian mixture recovered nearly all of its specification uncertainty by the cap. The dynamics-only mixture gained **19.15 percentage points** from $k=64$ to $128$ and still had an **11.62%** gap. The static mixtures have distinct observable stationary statistics, so their theoretical gap tends to zero as the component becomes identifiable. The Gaussian mixtures differ in second-coordinate means or first-coordinate lag-one covariance. The three static Mess3 components have adjacent-repeat probabilities of about 0.674, 0.444, and 0.424. The finite-horizon curves show how much identification has occurred within the tested range.

## Shared-prefix Mess3 comparison

![Noisy-head remaining gaps and paired gain differences for anchored and static Mess3](figures/exp01-mess3-comparison.png)

*Figure 2. The left panel shows the remaining gap and the anchored lower bound on its limiting value. The right panel shows static minus anchored gain on identical observed prefixes, with paired 95% intervals.*

| Lookahead | Noisy gain difference (95% CI) | Identity gain difference (95% CI) |
|---:|---:|---:|
| 1 | −0.0591 [−0.0613, −0.0570] | −0.1166 [−0.1201, −0.1130] |
| 2 | −0.0694 [−0.0720, −0.0669] | −0.1384 [−0.1427, −0.1341] |
| 4 | −0.0668 [−0.0695, −0.0640] | −0.1326 [−0.1372, −0.1280] |
| 8 | −0.0532 [−0.0560, −0.0503] | −0.1041 [−0.1089, −0.0992] |
| 16 | −0.0301 [−0.0332, −0.0270] | −0.0556 [−0.0609, −0.0503] |
| 32 | +0.0029 [−0.0006, +0.0064] | +0.0136 [+0.0074, +0.0198] |
| 64 | +0.0401 [+0.0362, +0.0441] | +0.0901 [+0.0829, +0.0973] |
| 128 | +0.0746 [+0.0704, +0.0788] | +0.1567 [+0.1490, +0.1644] |

At $k=32$ the pooled noisy-head gain difference was **0.0029 nats**, with an interval spanning zero. At that horizon the two prefix-source strata still favored different constructions. By $k=64$, the static gain was higher in both strata. At $k=128$, the pooled static advantage was **0.0746 nats** with the noisy head and **0.1567 nats** with the identity head.

The noisy-head gaps at $k=128$ were **0.0954 nats** for anchored Mess3 and **0.0964 nats** for static Mess3. The paired gap difference, static minus anchored, was **0.0011 nats** with a 95% interval of **[−0.0016, 0.0037]**. The anchored endpoint bracket places its limiting gap at about **0.0954 nats**. The static gap shrank by **0.0345 nats** over the final doubling. The positive anchored gap persists under the identity head, where it measures uncertainty about the anchored state itself.

## Specification gain with deterministic emissions

Anchored CpG is the deterministic-emission case in this run. Each of its eight states emits a single nucleotide with probability 1. The four nucleotide emissions are shared by the background and island regions, so each observed nucleotide leaves two possible hidden states. A fully state-revealing emission variant and an emission-noise sweep remain unmeasured. [CpG emission matrix](../../../cfg/process/cpg_island.yaml)

![Absolute CpG specification gain at every lookahead with both target heads](figures/exp01-cpg-specification-gain.png)

*Figure 3. Mean specification gain $L(x;k)$ in nats for deterministic CpG emissions. Each dashed line shows the mean $R_{\mathrm{spec}}$ for that target head.*

All table entries for gain are in nats. With both deterministic CpG emissions and the identity head, mean gain rose from **0.0388 nats** at $k=1$ to **1.3916 nats** at $k=2$, when the continuation first reached the anchor. It reached **1.4929 nats** at $k=128$ out of **1.5800 nats** of specification uncertainty.

| Lookahead $k$ | Noisy-head gain (95% CI) | Identity-head gain (95% CI) | Suffix expectation |
|---:|---:|---:|---|
| 1 | 0.0264 [0.0262, 0.0265] | 0.0388 [0.0385, 0.0391] | Exact enumeration |
| 2 | 0.9343 [0.9336, 0.9350] | 1.3916 [1.3913, 1.3919] | Exact enumeration |
| 4 | 0.9424 [0.9420, 0.9429] | 1.4038 [1.4032, 1.4044] | Exact enumeration |
| 8 | 0.9563 [0.9559, 0.9566] | 1.4245 [1.4233, 1.4256] | 256 conditional rollouts |
| 16 | 0.9754 [0.9747, 0.9762] | 1.4530 [1.4511, 1.4549] | 256 conditional rollouts |
| 32 | 0.9935 [0.9923, 0.9947] | 1.4796 [1.4770, 1.4821] | 256 conditional rollouts |
| 64 | 1.0017 [1.0003, 1.0031] | 1.4914 [1.4886, 1.4943] | 256 conditional rollouts |
| 128 | 1.0027 [1.0012, 1.0041] | 1.4929 [1.4900, 1.4957] | 256 conditional rollouts |

## Residual aleatoric uncertainty

The run included a **two-head control** on the same HMM, prefixes, and continuations. The configured noisy heads leave positive residual uncertainty, $R_{\mathrm{res}}(x)=\mathbb E_{Z\mid x}H(Y\mid Z)$. The identity head $Y=Z$ makes this quantity exactly zero in every arm. The noisy heads used here have equal-entropy rows within each arm, so posterior refinement leaves their residual term constant at every lookahead.

The table reports mean values in nats. The identity head has positive specification gain despite zero residual uncertainty. Switching the head also changes how much the target depends on the intent, so it changes $R_{\mathrm{spec}}$ and the absolute gain.

| Case | Noisy $R_{\mathrm{res}}$ | Noisy $R_{\mathrm{spec}}$ | Noisy $L(128)$ | Identity $R_{\mathrm{spec}}$ | Identity $L(128)$ |
|---|---:|---:|---:|---:|---:|
| Anchored CpG | 0.7146 | 1.0583 | 1.0027 | 1.5800 | 1.4929 |
| Anchored Gaussian | 0.4227 | 0.1833 | 0.1549 | 0.5078 | 0.4192 |
| Anchored Mess3, base | 0.6390 | 0.2812 | 0.2194 | 0.7283 | 0.5573 |
| Static Gaussian, mean-separated | 0.5267 | 0.3445 | 0.3415 | 0.6807 | 0.6741 |
| Static Gaussian, dynamics-only | 0.5267 | 0.4736 | 0.4186 | 0.9268 | 0.8103 |
| Anchored Mess3, shared-prefix pair | 0.5267 | 0.1784 | 0.0831 | 0.3744 | 0.1665 |
| Static Mess3, shared-prefix pair | 0.5267 | 0.2541 | 0.1577 | 0.5114 | 0.3232 |

### Target-head temperature sweep

**Nils Slurm job 101428** · 3 December 2026 · completed in 1 min 36 s.

The sweep used each base process's configured lookahead and held the HMM, prefixes, and continuations fixed across temperatures. Anchored CpG used $k=8$, anchored Gaussian used $k=16$, and the other three processes used $k=32$. Each process contributed 5,000 prefixes and 256 conditional rollouts per prefix, with seed 42. For finite positive $\tau$, each target-head row was transformed as $p_\tau(y\mid z)\propto p(y\mid z)^{1/\tau}$. The endpoints were the identity head at $\tau=0$ and the uniform head at $\tau=\infty$. The configured head is at $\tau=1$. [Sweep implementation](../../../src/sea_hmm/selection/residual_temperature.py)

#### Absolute gain and residual uncertainty

![Mean specification uncertainty and lookahead gain across temperatures for all five base processes](figures/exp01-temperature-gain.png)

*Figure 4. Mean specification uncertainty and lookahead gain in nats. The horizontal axis gives equal spacing to successive grid values, with selected temperatures labeled. Vertical scales vary by process.*

Mean $R_{\mathrm{res}}$ increased at every temperature step in all five processes. Mean $R_{\mathrm{spec}}$ and absolute gain $\overline{L_k}$ decreased at every step. At $\tau=8$, the gain was about **0.67% to 1.00%** of the identity-head gain, depending on the process. At the uniform endpoint the target is independent of intent, both specification uncertainty and lookahead gain were zero to numerical precision, and mean residual uncertainty reached $\log|Y|$. For these symmetric heads, warming is equivalent to randomly replacing a colder head’s output with a uniform label. The data-processing inequality predicts the decline in both target–intent information and lookahead gain.

**Mean lookahead gain $\overline{L_k}$ in nats**

| Temperature | CpG | Anchored Gaussian | Anchored Mess3 | Mean-separated Gaussian | Dynamics-only Gaussian |
|---:|---:|---:|---:|---:|---:|
| 0 | 1.4242 | 0.4191 | 0.5573 | 0.4903 | 0.4308 |
| 0.25 | 1.4241 | 0.4147 | 0.5553 | 0.4897 | 0.4305 |
| 0.5 | 1.3985 | 0.3319 | 0.4705 | 0.4488 | 0.3986 |
| 0.75 | 1.2318 | 0.2270 | 0.3268 | 0.3485 | 0.3119 |
| 1 | 0.9560 | 0.1548 | 0.2195 | 0.2529 | 0.2263 |
| 1.5 | 0.4978 | 0.0806 | 0.1089 | 0.1355 | 0.1202 |
| 2 | 0.2697 | 0.0481 | 0.0626 | 0.0802 | 0.0706 |
| 3 | 0.1053 | 0.0224 | 0.0277 | 0.0362 | 0.0315 |
| 4 | 0.0537 | 0.0128 | 0.0154 | 0.0202 | 0.0175 |
| 8 | 0.0112 | 0.0032 | 0.0037 | 0.0049 | 0.0042 |
| ∞ | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

**Mean prefix residual uncertainty $\overline{R_{\mathrm{res}}}$ in nats**

| Temperature | CpG | Anchored Gaussian | Anchored Mess3 | Mean-separated Gaussian | Dynamics-only Gaussian |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| 0.25 | 0.00004 | 0.00769 | 0.00455 | 0.00130 | 0.00130 |
| 0.5 | 0.03704 | 0.13544 | 0.15680 | 0.08990 | 0.08990 |
| 0.75 | 0.29189 | 0.30270 | 0.42585 | 0.31142 | 0.31142 |
| 1 | 0.71460 | 0.42271 | 0.63903 | 0.52668 | 0.52668 |
| 1.5 | 1.39304 | 0.55030 | 0.86756 | 0.79333 | 0.79333 |
| 2 | 1.71606 | 0.60728 | 0.96547 | 0.91869 | 0.91869 |
| 3 | 1.94090 | 0.65304 | 1.03972 | 1.01794 | 1.01794 |
| 4 | 2.00948 | 0.67018 | 1.06593 | 1.05372 | 1.05372 |
| 8 | 2.06502 | 0.68730 | 1.09072 | 1.08778 | 1.08778 |
| ∞ | 2.07944 | 0.69315 | 1.09861 | 1.09861 | 1.09861 |

#### Recovered share of specification uncertainty

![Share recovered versus residual uncertainty, with a second panel showing change from the identity head](figures/exp01-temperature-recovery.png)

*Figure 5. The left panel shows $\overline{L_k}/\overline{R_{\mathrm{spec}}}$, and the right panel shows its change from the identity head. Each line ends at $\tau=8$. At the uniform endpoint the ratio is undefined.*

The recovered fraction moved by at most **2.14 percentage points** within any process across the finite grid. The largest change was in anchored Gaussian, from **82.53%** at the identity head to **84.67%** at $\tau=8$. For CpG the ratio first rose to **90.33%** at the configured head and then fell to **89.18%**. These changes are small relative to the loss of absolute gain. The intervals below use paired prefix-level changes and a delta-method approximation for the ratio of means.

| Process | Lookahead | Identity head | Configured head | Temperature 8 | Change from 0 to 8 (pp, 95% CI) |
|---|---:|---:|---:|---:|---:|
| Anchored CpG | 8 | 90.14% | 90.33% | 89.18% | −0.96 [−1.05, −0.87] |
| Anchored Gaussian | 16 | 82.53% | 84.48% | 84.67% | +2.13 [+2.12, +2.15] |
| Anchored Mess3 | 32 | 76.53% | 78.04% | 77.72% | +1.20 [+1.16, +1.24] |
| Static Gaussian, mean-separated | 32 | 72.02% | 73.42% | 73.29% | +1.26 [+1.24, +1.29] |
| Static Gaussian, dynamics-only | 32 | 46.49% | 47.78% | 46.47% | −0.017 [−0.033, +0.0001] |

#### Isolation checks

All **55 process–temperature combinations** and **275,000 per-prefix checks** were present. The sampled oracle checks produced **zero bound flags**. Across all 55 cells, the nominal paired 95% intervals for the difference between direct expected target KL and the gap-based gain included zero. The largest absolute mean discrepancy was **0.00041 nats**. The maximum absolute per-prefix change in the residual term after averaging continuations was **$9.3\times10^{-16}$ nats**.

The configured target heads have equal-entropy rows within each process at every temperature. At a fixed temperature, changing the posterior over intents therefore preserves the residual term. The uniform head gives the largest residual term and a zero gain, an endpoint check that the estimator assigns gain only to specification uncertainty. The separate blind-spot control, with identical head rows for only a confusable subset of states, remains unmeasured. [Batch proposal](../01batch_exp_30_11.md#1-tightness-asymptotics-and-structural-blind-spots)

## Bound and monotonicity checks

The exact checks tested $0\le L(x;k)\le R_{\mathrm{spec}}(x)$, nondecreasing gain across horizons, and agreement between the direct KL and gap-based estimators. The worst exact-estimator difference was $2.2\times10^{-15}$ nats.

| Estimator | Prefix × head × horizon checks | Bound flags | Decrease flags |
|---|---:|---:|---:|
| Exact suffix enumeration | 120,000 | 0 | 0 |
| Conditional Monte Carlo | 440,000 | 128 | 611 |

Sampled flags used nominal pointwise uncertainty and include correlated checks on shared paths. All aggregate intervals were compatible with the bound and monotonicity at the $10^{-9}$-nat numerical tolerance. The two mean decreases beyond the tolerance had magnitudes below $1.5\times10^{-8}$ nats, with intervals spanning zero.

A deterministic follow-up rechecked every flagged Mess3 row at $k=8$ by enumerating all 6,561 suffixes. It also rechecked every flagged mean-separated Gaussian row by integrating over the sufficient sum of its second-coordinate suffix observations. The Gaussian results agreed within $1.9\times10^{-7}$ nats between 128- and 256-node quadrature.

| Deterministic recheck | Flagged rows rechecked | Passed |
|---|---:|---:|
| Base anchored Mess3 at $k=8$ | 47 | 47 |
| Shared-prefix anchored Mess3 at $k=8$ | 185 | 185 |
| Shared-prefix static Mess3 at $k=8$ | 13 | 13 |
| Mean-separated static Gaussian, all flagged horizons | 99 | 99 |

## Run record

The project ran at commit `14ba80f4fed6d2872406a5779964230b58512dff` with launcher commit `4d760edfc36daf564a5f3d7fb351acf286d80262`. The canonical artifacts on Nils are under `/shared/home/fedor.chernogorskii/agent/art/sea_hmm/sea-hmm-convergence-exp1/runs/101211`. The run contains `config.json`, `summary.csv`, `mess3_comparison.csv`, and seven per-prefix CSV files.

The temperature sweep ran at project commit `48e12566fabd893c81f066b4ac940a2388b821a6` with launcher commit `6c835f830ff4ab490d813ab0b7590d1f6385d832`. Its canonical artifacts on Nils are under `/shared/home/fedor.chernogorskii/agent/art/sea_hmm/sea-hmm-residual-temperature/runs/101428`. The run contains `config.json`, `summary.csv`, `recovery-vs-residual.svg`, and five per-prefix CSV files.

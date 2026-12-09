# Experiment 3 — When the clarification bound fails

In the exact Mess3 sweep, future-label leakage pushed the mean clarification gain above specification uncertainty at **\(\lambda=0.20713\)**. With the first-token intent anchor, shifting the window by four tokens produced an apparent gain above specification uncertainty on **76.53%** of prefix probability. The matched leakage control and the prefix-aware window control satisfied the bound throughout their sweeps.

## Setup

Both arms use the anchored Mess3 transitions, emissions, and label head from Experiment 1. The head assigns 0.80 probability to the matching label. We enumerate all 81 length-four prefixes and all 81 length-four continuations for each prefix. Shorter windows marginalize over the unused future suffix. All means and violation rates weight prefixes by their exact HMM probabilities. Information is in nats. A violation is an excess above \(10^{-9}\) nats. [Base configuration](../../../cfg/process/base/anchored_mess3.yaml) · [Runner](../../../src/sea_hmm/selection/assumption_stress.py)

## Intent sufficiency

The target anchor stays two observations ahead of the prefix. With probability \(\lambda\), the label copies the fourth future token instead of drawing from the original intent head. The matched control draws its replacement from the same token’s prefix-conditional marginal independently of the realized continuation and intent. The two laws therefore have the same \(p_\lambda(Y\mid x)\) for every prefix and mixing weight.

Each law has its own specification uncertainty \(R_{\mathrm{spec},\lambda}(x)=I_\lambda(Y;Z\mid x)\). Computing it requires averaging the future-dependent head over \(p(F\mid Z,x)\). The excess satisfies

\[
L_\lambda(x;4)-R_{\mathrm{spec},\lambda}(x)
= I_\lambda(Y;F\mid Z,x)-I_\lambda(Y;Z\mid F,x).
\]

The first term is the residual information the continuation reveals. The second is the specification information still unresolved after the continuation. At \(\lambda=0.21\), the first term averaged 0.04376 nats and the second averaged 0.04246 nats, giving a mean excess of 0.00130 nats. The mean specification risk of the clean law was 0.28201 nats. The gain at \(\lambda=0.21\) was 0.25832 nats, so comparing against the fixed clean risk would miss this violation.

| \(\lambda\) | Gain | Specification | Mean excess | Prefix probability in violation |
|---:|---:|---:|---:|---:|
| 0.00 | 0.21676 | 0.28201 | −0.06526 | 0.00% |
| 0.20 | 0.25499 | 0.25818 | −0.00319 | 0.00% |
| 0.21 | 0.25832 | 0.25703 | +0.00130 | 75.09% |
| 0.22 | 0.26178 | 0.25588 | +0.00590 | 96.28% |
| 0.23 | 0.26535 | 0.25473 | +0.01062 | 100.00% |
| 0.50 | 0.40509 | 0.22509 | +0.18000 | 100.00% |
| 1.00 | 0.98476 | 0.17626 | +0.80850 | 100.00% |

The sweep scanned \(\lambda\) in steps of 0.01 and refined observed sign changes to brackets at most \(10^{-8}\) wide. Individual Mess3 crossings ranged from **0.20151** to **0.22319**. The matched control revealed zero residual information to numerical precision and had zero violations at all 101 grid points. The crossing table records sign changes bracketed by the grid. [Leakage summary](../../../runs/exp03/exp3-v1/leakage-summary.csv) · [Crossing brackets](../../../runs/exp03/exp3-v1/leakage-crossings.csv)

![Mean excess for future-copy labels and the matched Mess3 control](figures/exp03-leakage-excess.svg)

![Residual information revealed and specification still unresolved in Mess3](figures/exp03-leakage-mechanism.svg)

![Probability mass of Mess3 prefixes above the bound by label mixing weight](figures/exp03-leakage-violation-rate.svg)

**Binary counterexample.** With a constant prefix, a uniform binary intent, symmetric 90%-accurate head rows, and an independent fair future token, the clarification gain is \(\log 2-h(0.5+0.5\lambda)\). Specification uncertainty is \(\log 2-h(0.5+0.4(1-\lambda))\), where \(h\) is binary entropy in nats. Equating the two gives \(\lambda=4/9\), within the emitted bracket.

## Refinement consistency

Here labels come from the clean head. The fixed-length window \(W=X_{k+1:t+k}\) drops the first \(k\) observations. The window-only posterior \(p(Y\mid W)\) marginalizes all compatible dropped observations at the window’s original time offset. Both predictors forecast the same label anchored at the same absolute time. The prefix-aware predictor also observes \(x\).

The table gives the apparent gain \(\mathbb E[\mathrm{KL}(p(Y\mid W)\Vert p(Y\mid x))\mid x]\), the prefix-aware gain, and the expected extra log loss from forgetting, \(\mathbb E[\mathrm{KL}(p(Y\mid x,W)\Vert p(Y\mid W))\mid x]\). At \(k=0\), all three quantities are zero. [Window scores](../../../runs/exp03/exp3-v1/window-summary.csv)

| Intent anchor | \(k\) | Specification | Window divergence | Prefix-aware gain | Forgetting cost | Mean excess | Prefix probability in violation |
|:---|---:|---:|---:|---:|---:|---:|---:|
| First token | 1 | 0.11467 | 0.09776 | 0.00109 | 0.09945 | −0.01692 | 38.72% |
| First token | 2 | 0.11467 | 0.17847 | 0.00137 | 0.16870 | +0.06380 | 67.37% |
| First token | 4 | 0.11467 | 0.28224 | 0.00146 | 0.25326 | +0.16757 | 76.53% |
| Two tokens ahead | 1 | 0.28201 | 0.07072 | 0.06975 | 0.00077 | −0.21130 | 0.00% |
| Two tokens ahead | 2 | 0.28201 | 0.17180 | 0.16870 | 0.00137 | −0.11022 | 0.00% |
| Two tokens ahead | 4 | 0.28201 | 0.24700 | 0.21676 | 0.01275 | −0.03501 | 0.00% |

For the first-token anchor and prefix `1 1 1 1`, specification uncertainty was only 0.01557 nats. At \(k=4\), the window divergence rose to 0.27461 nats and the prefix-aware gain stayed below \(2\times10^{-7}\) nats. Using the window alone cost 0.24493 nats in expected log loss for that prefix. Across violating prefixes at the same horizon, the mean excess was 0.27920 nats. [Per-prefix window scores](../../../runs/exp03/exp3-v1/per_prefix/window.csv)

![Mean excess above specification uncertainty for window-only and prefix-aware forecasts](figures/exp03-window-excess.svg)

**Binary counterexample.** The first token reveals which of two equally likely components generated the sequence. The second token is identical under both components. When the window retains only that second token, specification uncertainty and prefix-aware gain are zero, while the apparent gain is \(\mathrm{KL}(\operatorname{Ber}(0.5)\Vert\operatorname{Ber}(0.9))=0.510826\) nats. The log-loss cost of forgetting is 0.368064 nats.

## Reproduce

Run from the `sea_hmm` package root with a fresh output directory.

```sh
python -m sea_hmm.selection.assumption_stress --output runs/exp03/exp3-v1
```

The run writes the resolved configurations, weighted summaries, crossing brackets, per-prefix scores, and four figures. [Run manifest](../../../runs/exp03/exp3-v1/config.json)

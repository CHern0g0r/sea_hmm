# Experiment 6 — Epistemic disagreement as an OOD detector

**Martin suite `exp6-v1`** · **Completed 12 December 2026 at 04:33 Muscat time** · Calibration `109431` · Training `109432` · Scoring `109433` · Reporting `109434`

BALD had a mean Full-ID AUROC of **0.505** at equal ensemble size. Far dynamics shifts reduced its mean AUROC by **0.114** relative to near dynamics shifts. BALD’s clearest advantage over total predictive entropy was in the residual Hard-ID control, where AUROC was **0.667 vs. 0.328** and FPR at 95% OOD recall was **78.9% vs. 97.9%**.

## Evaluation and calibration

The main evaluation covered seven HMM configurations, two architectures, and training cohorts of 5,000 and 100,000 episodes. Main ensembles reused Experiment 5 checkpoints. Separate ensembles supplied the matched-length and residual-head controls. At equal size, both architectures used 40 members. In the main evaluation, the architecture-specific setting used 20 Transformer members in four process–training-size cells and 40 members in the other pools. The controls reused those ensemble sizes. [Experiment design](02batch_exp_09_12.md) · [Experiment 5 selections](exp05.md)

Each comparison used 1,024 held-out OOD prefixes and either all 1,024 ID prefixes or the 205 ID prefixes with the highest oracle specification or residual uncertainty. AUPRC was weighted to 50% OOD prevalence. The specification lower-bound detector used 128 ID-conditioned continuations per prefix. The run produced 1,600 control checkpoints, 476 score artifacts, 8,160 detector rows, and 816 paired Hard-ID contrasts. [Scoring runner](../../../src/sea_hmm/experiments/exp6.py) · [Reporting code](../../../src/sea_hmm/experiments/ood_reporting.py)

All 20 near/far pairs had disjoint 95% Monte Carlo intervals in the intended order. All 20 matched-distance variants met the tolerance around 0.05 nats per observation. The largest difference between the calibrated dynamics and emission distances in any scenario was 0.00198 nats per observation. Distances and intervals were evaluated on 50,000 independent prefixes per variant.

| Shift type | Near $d_t$ range | Calibrated $d_t$ range | Far $d_t$ range |
|---|---:|---:|---:|
| Dynamics | 0.00177–0.01049 | 0.04883–0.05130 | 0.13514–0.80433 |
| Emissions | 0.00165–0.01444 | 0.04882–0.05051 | 0.10311–2.46493 |

## H6.1 — Shift severity and detector performance

The following are unweighted means over the 168 main, Full-ID comparisons per detector at equal ensemble size. The oracle likelihood ratio uses the designated OOD law and the ID law.

| Detector | AUROC | AUPRC | FPR at 95% OOD recall |
|---|---:|---:|---:|
| BALD | 0.505 | 0.515 | 89.4% |
| Total predictive entropy | 0.482 | 0.509 | 90.0% |
| Mean member entropy | 0.483 | 0.510 | 89.9% |
| Specification lower bound | 0.477 | 0.503 | 94.1% |
| Oracle likelihood ratio | 0.834 | 0.828 | 44.9% |

BALD's response to shift severity varied by process. In the 28 Full-ID comparisons per shift type, far dynamics improved AUROC in only seven cases. Far emissions improved it in 16. Mean OOD disagreement fell for both shift types when averaged across the 28 cases. Within each process–architecture–training-size cell, the median Spearman correlation between audited divergence and mean OOD BALD across the six shifts was **−0.086**. Eight of 28 cells had a positive correlation. These results give little support to H6.1 as a general severity effect.

| Shift type | BALD AUROC, near → far | AUROC higher on far | Mean OOD BALD, near → far (nats) | BALD higher on far |
|---|---:|---:|---:|---:|
| Dynamics | 0.527 → 0.413 | 7 / 28 | 0.00638 → 0.00317 | 6 / 28 |
| Emissions | 0.508 → 0.536 | 16 / 28 | 0.00591 → 0.00534 | 12 / 28 |

For the transition-smoothed static Mess3 Transformer at $N=5{,}000$, far dynamics produced BALD AUROC **0.059** with oracle AUROC **0.99995**. Mean BALD fell from **0.01346 nats on ID** to **0.00228 on OOD**. Under far dynamics in the anchored Gaussian LSTM at the same training size, BALD AUROC reached **0.913**. The architecture-specific ensemble sizes gave similar pooled far-minus-near changes of **−0.110** for dynamics and **+0.027** for emissions.

## H6.2 — Hard-ID controls

AUROC drop is Full-ID AUROC minus Hard-ID AUROC within the same head. Negative values indicate higher AUROC on the restricted ID cohort. Each row averages 168 equal-size comparisons.

| Hard-ID control | Detector | Full-ID AUROC | Hard-ID AUROC | AUROC drop | Hard-ID FPR at 95% recall |
|---|---|---:|---:|---:|---:|
| Specification | BALD | 0.505 | 0.238 | 0.268 | 98.6% |
| Specification | Total predictive entropy | 0.482 | 0.171 | 0.312 | 99.0% |
| Residual | BALD | 0.511 | 0.667 | −0.156 | 78.9% |
| Residual | Total predictive entropy | 0.470 | 0.328 | 0.141 | 97.9% |

**Specification.** BALD lost 0.044 less AUROC on average. The paired 95% bootstrap intervals favored BALD in 107 of 168 comparisons for AUROC degradation and in only 16 for FPR. The respective counts favoring total entropy were 34 and six. At 95% recall, BALD flagged every Hard-ID prefix in 123 comparisons. H6.2 received support for relative AUROC degradation on this control, with a limited false-positive benefit.

**Residual.** BALD reduced the mean AUROC drop by **0.297** and the mean FPR by **18.9 percentage points**. The paired intervals favored BALD in 158 of 168 comparisons for degradation and in 107 for FPR. They favored total entropy in ten and six comparisons, respectively. The residual-head control gives stronger support to H6.2. Its mean BALD false-positive rate of 78.9% still limits detection at the chosen recall. Architecture-specific sizes preserved both overall findings.

The bootstrap intervals are per comparison. They use 1,000 paired resamples of the same OOD prefixes and the same Hard-ID and remaining ID strata. The counts describe the comparisons in this suite and reuse several held-out cohorts.

## H6.3 — Architecture sensitivity at matched divergence

The architecture gap is Transformer AUROC minus LSTM AUROC for BALD on Full-ID. The interaction subtracts the emission gap from the dynamics gap. Each row averages the main conditions within its track at a calibrated distance of approximately 0.05 nats per observation.

| Track | Ensemble-size setting | Process–training-size cells | Dynamics gap | Emission gap | Interaction |
|---|---|---:|---:|---:|---:|
| Anchored | Equal | 4 | −0.034 | +0.001 | −0.035 |
| Anchored | Architecture-specific | 4 | −0.034 | +0.001 | −0.035 |
| Static | Equal | 10 | +0.014 | −0.031 | +0.045 |
| Static | Architecture-specific | 10 | +0.018 | −0.028 | +0.046 |

At equal ensemble size, nine of ten static cells had a positive interaction, while three of four anchored cells had a negative one. The anchored Gaussian interaction changed from **−0.193** at $N=5{,}000$ to **+0.115** at $N=100{,}000$. The dynamics-only static Gaussian at $N=100{,}000$ had an interaction of **+0.234**. The observed interaction varies by track, process, and training size. These are descriptive contrasts.

The $t=32$ control gives the following anchored and static AUROCs at equal size. Each entry averages the two training sizes. The static column averages three Mess3 or two Gaussian processes, as appropriate. Matching prefix length preserves each task's configured lookahead and target head.

| Family | Architecture | Dynamics, anchored / static | Emissions, anchored / static |
|---|---|---:|---:|
| Mess3 | LSTM | 0.534 / 0.408 | 0.483 / 0.643 |
| Mess3 | Transformer | 0.572 / 0.406 | 0.552 / 0.618 |
| Gaussian | LSTM | 0.646 / 0.394 | 0.540 / 0.542 |
| Gaussian | Transformer | 0.596 / 0.396 | 0.548 / 0.526 |

At the common prefix length, anchored cases had higher mean dynamics AUROC in both families and architectures. Emission performance favored the static track in Mess3 and differed by at most 0.022 in the Gaussian comparisons.

## Per-process near- and far-OOD results

These tables use the main Full-ID evaluation with 40 members per ensemble. AUPRC uses 50% OOD prevalence. FPR is the percentage of ID prefixes flagged at 95% OOD recall. The specification bound is the continuation-based lower bound, and the oracle LLR is the oracle log-likelihood ratio.

The reviews average the relevant model, training-size, and near/far comparisons equally. To measure OODness per prefix, they use the oracle LLR, which ranks posterior OOD probability for fixed class priors. Here $\rho$ is the mean of the per-comparison Spearman correlations between BALD and oracle LLR across the 1,024 ID and 1,024 OOD prefixes. This is a prefix-level measure. H6.1 also compares mean OOD BALD with divergence $d_t$ across whole shifts.

### Anchored Mess3

**Estimator quality.** BALD averaged 0.502 AUROC, 0.493 AUPRC, and 87.9% FPR. Member entropy led the learned scores on all three pooled metrics at 0.605, 0.582, and 74.5%.

**Shift and architecture.** BALD detected dynamics more readily than emissions by mean AUROC (0.548 vs. 0.456). The Transformer led the LSTM on all three BALD metrics, including AUROC of 0.557 vs. 0.448. With member entropy, the Transformer also led on AUROC, and the LSTM had the higher AUPRC.

**Training size and score direction.** From 5,000 to 100,000 episodes, pooled BALD AUROC rose from 0.489 to 0.515 and AUPRC rose from 0.484 to 0.503, alongside an increase in FPR from 85.0% to 90.8%. The AUROC gain came from the LSTM. The mean $\rho$ was +0.040, with +0.152 for far dynamics and −0.186 for far emissions. Higher BALD was informative mainly for dynamics.

#### AUROC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.511 | 0.586 | 0.594 | 0.495 | 0.650 |
| LSTM | 5,000 | Far dynamics | 0.433 | 0.892 | 0.930 | 0.740 | 1.000 |
| LSTM | 5,000 | Near emissions | 0.494 | 0.542 | 0.547 | 0.527 | 0.688 |
| LSTM | 5,000 | Far emissions | 0.238 | 0.176 | 0.182 | 0.570 | 0.986 |
| Transformer | 5,000 | Near dynamics | 0.520 | 0.528 | 0.529 | 0.535 | 0.650 |
| Transformer | 5,000 | Far dynamics | 0.673 | 0.757 | 0.762 | 0.810 | 1.000 |
| Transformer | 5,000 | Near emissions | 0.508 | 0.531 | 0.532 | 0.537 | 0.688 |
| Transformer | 5,000 | Far emissions | 0.536 | 0.657 | 0.660 | 0.531 | 0.986 |
| LSTM | 100,000 | Near dynamics | 0.509 | 0.537 | 0.537 | 0.531 | 0.650 |
| LSTM | 100,000 | Far dynamics | 0.496 | 0.865 | 0.866 | 0.801 | 1.000 |
| LSTM | 100,000 | Near emissions | 0.505 | 0.548 | 0.548 | 0.533 | 0.688 |
| LSTM | 100,000 | Far emissions | 0.394 | 0.539 | 0.540 | 0.519 | 0.986 |
| Transformer | 100,000 | Near dynamics | 0.516 | 0.535 | 0.535 | 0.532 | 0.650 |
| Transformer | 100,000 | Far dynamics | 0.729 | 0.810 | 0.815 | 0.808 | 1.000 |
| Transformer | 100,000 | Near emissions | 0.536 | 0.545 | 0.545 | 0.536 | 0.688 |
| Transformer | 100,000 | Far emissions | 0.435 | 0.555 | 0.556 | 0.514 | 0.986 |

#### AUPRC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.497 | 0.561 | 0.567 | 0.486 | 0.627 |
| LSTM | 5,000 | Far dynamics | 0.420 | 0.834 | 0.908 | 0.681 | 1.000 |
| LSTM | 5,000 | Near emissions | 0.487 | 0.535 | 0.545 | 0.515 | 0.674 |
| LSTM | 5,000 | Far emissions | 0.354 | 0.339 | 0.340 | 0.525 | 0.981 |
| Transformer | 5,000 | Near dynamics | 0.514 | 0.521 | 0.521 | 0.531 | 0.627 |
| Transformer | 5,000 | Far dynamics | 0.560 | 0.624 | 0.631 | 0.760 | 1.000 |
| Transformer | 5,000 | Near emissions | 0.501 | 0.517 | 0.518 | 0.534 | 0.674 |
| Transformer | 5,000 | Far emissions | 0.537 | 0.588 | 0.580 | 0.500 | 0.981 |
| LSTM | 100,000 | Near dynamics | 0.511 | 0.534 | 0.534 | 0.526 | 0.627 |
| LSTM | 100,000 | Far dynamics | 0.459 | 0.811 | 0.814 | 0.746 | 1.000 |
| LSTM | 100,000 | Near emissions | 0.501 | 0.537 | 0.537 | 0.528 | 0.674 |
| LSTM | 100,000 | Far emissions | 0.438 | 0.516 | 0.517 | 0.505 | 0.981 |
| Transformer | 100,000 | Near dynamics | 0.513 | 0.529 | 0.530 | 0.528 | 0.627 |
| Transformer | 100,000 | Far dynamics | 0.609 | 0.717 | 0.728 | 0.757 | 1.000 |
| Transformer | 100,000 | Near emissions | 0.519 | 0.531 | 0.531 | 0.531 | 0.674 |
| Transformer | 100,000 | Far emissions | 0.476 | 0.516 | 0.515 | 0.501 | 0.981 |

#### FPR at 95% OOD recall

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 90.2% | 89.7% | 89.4% | 95.8% | 86.3% |
| LSTM | 5,000 | Far dynamics | 79.3% | 25.1% | 22.5% | 71.9% | 0.0% |
| LSTM | 5,000 | Near emissions | 92.7% | 93.2% | 93.8% | 94.9% | 81.5% |
| LSTM | 5,000 | Far emissions | 98.7% | 94.4% | 94.1% | 86.3% | 4.2% |
| Transformer | 5,000 | Near dynamics | 93.5% | 92.4% | 92.4% | 95.5% | 86.3% |
| Transformer | 5,000 | Far dynamics | 60.7% | 48.3% | 48.2% | 57.6% | 0.0% |
| Transformer | 5,000 | Near emissions | 94.9% | 91.2% | 91.2% | 95.1% | 81.5% |
| Transformer | 5,000 | Far emissions | 70.0% | 56.2% | 55.3% | 89.0% | 4.2% |
| LSTM | 100,000 | Near dynamics | 93.8% | 93.0% | 93.0% | 96.4% | 86.3% |
| LSTM | 100,000 | Far dynamics | 96.5% | 44.0% | 44.0% | 63.3% | 0.0% |
| LSTM | 100,000 | Near emissions | 94.5% | 93.8% | 93.5% | 95.4% | 81.5% |
| LSTM | 100,000 | Far emissions | 98.4% | 76.3% | 76.3% | 92.9% | 4.2% |
| Transformer | 100,000 | Near dynamics | 97.6% | 92.8% | 93.0% | 96.1% | 86.3% |
| Transformer | 100,000 | Far dynamics | 61.5% | 44.4% | 44.5% | 58.9% | 0.0% |
| Transformer | 100,000 | Near emissions | 94.0% | 92.0% | 92.0% | 95.0% | 81.5% |
| Transformer | 100,000 | Far emissions | 90.2% | 70.2% | 69.7% | 92.8% | 4.2% |

### Static Mess3, transition-smoothed

**Estimator quality.** BALD led the learned scores on all three pooled metrics, with AUROC 0.439, AUPRC 0.474, and FPR 90.2%. The low AUROC includes a strong reversal on far dynamics.

**Shift and architecture.** With high BALD treated as OOD, emissions had the higher mean AUROC (0.491 vs. 0.387 for dynamics). All four far-dynamics comparisons ranked OOD toward lower BALD. For the Transformer trained on 5,000 episodes, reversing BALD raised far-dynamics AUROC from 0.059 to 0.941 and AUPRC from 0.313 to 0.931, and reduced FPR from 99.9% to 27.2%. Across the original scores, the LSTM led on all three BALD metrics, with AUROC 0.473 vs. 0.405.

**Training size and score direction.** At 100,000 episodes, pooled BALD AUROC and AUPRC improved from 0.417 and 0.464 to 0.461 and 0.484, and FPR fell from 92.3% to 88.1%. The Transformer drove most of the AUROC gain. The mean $\rho$ was +0.012. It was +0.166 for near dynamics and −0.380 for far dynamics, so stronger dynamics shifts changed the direction of the relationship.

#### AUROC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.506 | 0.508 | 0.508 | 0.528 | 0.611 |
| LSTM | 5,000 | Far dynamics | 0.306 | 0.018 | 0.018 | 0.121 | 1.000 |
| LSTM | 5,000 | Near emissions | 0.531 | 0.533 | 0.533 | 0.539 | 0.590 |
| LSTM | 5,000 | Far emissions | 0.549 | 0.582 | 0.582 | 0.413 | 0.989 |
| Transformer | 5,000 | Near dynamics | 0.545 | 0.545 | 0.544 | 0.555 | 0.611 |
| Transformer | 5,000 | Far dynamics | 0.059 | 0.072 | 0.074 | 0.108 | 1.000 |
| Transformer | 5,000 | Near emissions | 0.540 | 0.548 | 0.547 | 0.546 | 0.590 |
| Transformer | 5,000 | Far emissions | 0.301 | 0.379 | 0.386 | 0.336 | 0.989 |
| LSTM | 100,000 | Near dynamics | 0.531 | 0.507 | 0.507 | 0.533 | 0.611 |
| LSTM | 100,000 | Far dynamics | 0.293 | 0.015 | 0.015 | 0.099 | 1.000 |
| LSTM | 100,000 | Near emissions | 0.552 | 0.533 | 0.533 | 0.543 | 0.590 |
| LSTM | 100,000 | Far emissions | 0.519 | 0.552 | 0.552 | 0.399 | 0.989 |
| Transformer | 100,000 | Near dynamics | 0.554 | 0.519 | 0.519 | 0.536 | 0.611 |
| Transformer | 100,000 | Far dynamics | 0.298 | 0.024 | 0.024 | 0.048 | 1.000 |
| Transformer | 100,000 | Near emissions | 0.562 | 0.542 | 0.542 | 0.547 | 0.590 |
| Transformer | 100,000 | Far emissions | 0.377 | 0.473 | 0.473 | 0.410 | 0.989 |

#### AUPRC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.511 | 0.515 | 0.519 | 0.531 | 0.610 |
| LSTM | 5,000 | Far dynamics | 0.378 | 0.308 | 0.308 | 0.326 | 1.000 |
| LSTM | 5,000 | Near emissions | 0.530 | 0.531 | 0.532 | 0.536 | 0.589 |
| LSTM | 5,000 | Far emissions | 0.530 | 0.521 | 0.519 | 0.436 | 0.983 |
| Transformer | 5,000 | Near dynamics | 0.538 | 0.536 | 0.535 | 0.558 | 0.610 |
| Transformer | 5,000 | Far dynamics | 0.313 | 0.316 | 0.316 | 0.323 | 1.000 |
| Transformer | 5,000 | Near emissions | 0.535 | 0.541 | 0.539 | 0.544 | 0.589 |
| Transformer | 5,000 | Far emissions | 0.378 | 0.421 | 0.435 | 0.398 | 0.983 |
| LSTM | 100,000 | Near dynamics | 0.530 | 0.518 | 0.518 | 0.535 | 0.610 |
| LSTM | 100,000 | Far dynamics | 0.374 | 0.308 | 0.308 | 0.321 | 1.000 |
| LSTM | 100,000 | Near emissions | 0.546 | 0.536 | 0.534 | 0.541 | 0.589 |
| LSTM | 100,000 | Far emissions | 0.502 | 0.499 | 0.497 | 0.434 | 0.983 |
| Transformer | 100,000 | Near dynamics | 0.543 | 0.529 | 0.529 | 0.537 | 0.610 |
| Transformer | 100,000 | Far dynamics | 0.373 | 0.310 | 0.310 | 0.312 | 1.000 |
| Transformer | 100,000 | Near emissions | 0.546 | 0.538 | 0.538 | 0.539 | 0.589 |
| Transformer | 100,000 | Far emissions | 0.455 | 0.470 | 0.466 | 0.442 | 0.983 |

#### FPR at 95% OOD recall

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 95.2% | 96.2% | 96.2% | 94.4% | 85.9% |
| LSTM | 5,000 | Far dynamics | 80.6% | 100.0% | 100.0% | 99.3% | 0.0% |
| LSTM | 5,000 | Near emissions | 93.6% | 95.9% | 95.9% | 93.8% | 89.8% |
| LSTM | 5,000 | Far emissions | 80.0% | 69.1% | 69.0% | 92.8% | 3.1% |
| Transformer | 5,000 | Near dynamics | 96.1% | 94.0% | 93.7% | 92.4% | 85.9% |
| Transformer | 5,000 | Far dynamics | 99.9% | 99.9% | 99.7% | 98.4% | 0.0% |
| Transformer | 5,000 | Near emissions | 96.2% | 93.7% | 93.5% | 93.5% | 89.8% |
| Transformer | 5,000 | Far emissions | 97.2% | 96.4% | 96.2% | 99.6% | 3.1% |
| LSTM | 100,000 | Near dynamics | 94.5% | 96.5% | 96.4% | 94.9% | 85.9% |
| LSTM | 100,000 | Far dynamics | 86.6% | 100.0% | 100.0% | 99.8% | 0.0% |
| LSTM | 100,000 | Near emissions | 93.2% | 95.7% | 95.8% | 93.0% | 89.8% |
| LSTM | 100,000 | Far emissions | 82.9% | 70.0% | 70.0% | 91.1% | 3.1% |
| Transformer | 100,000 | Near dynamics | 86.8% | 96.9% | 96.9% | 94.6% | 85.9% |
| Transformer | 100,000 | Far dynamics | 81.2% | 99.9% | 99.9% | 99.6% | 0.0% |
| Transformer | 100,000 | Near emissions | 90.4% | 95.3% | 95.5% | 93.8% | 89.8% |
| Transformer | 100,000 | Far emissions | 89.5% | 78.7% | 78.3% | 99.3% | 3.1% |

### Static Mess3, emission-smoothed

**Estimator quality.** All learned scores averaged between 0.427 and 0.431 AUROC. BALD averaged 0.428 AUROC and 0.471 AUPRC and led on FPR at 92.1%. Member entropy led on AUROC (0.431), and the specification bound led on AUPRC (0.475).

**Shift and architecture.** Emissions had the higher mean BALD AUROC (0.468 vs. 0.388 for dynamics). Far dynamics contained the strongest inverse signal. Its mean BALD AUROC was 0.221 and rose to 0.779 with a fixed reversal on those four comparisons. The LSTM led the Transformer on all pooled BALD metrics, with AUROC 0.443 vs. 0.413.

**Training size and score direction.** More episodes raised pooled BALD AUROC from 0.411 to 0.444 and AUPRC from 0.457 to 0.485, and lowered FPR from 92.8% to 91.3%. The mean $\rho$ was −0.064. Both near shift types had positive mean correlations, including +0.251 for dynamics. Far dynamics reversed the relationship to −0.489.

#### AUROC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.552 | 0.555 | 0.555 | 0.560 | 0.593 |
| LSTM | 5,000 | Far dynamics | 0.313 | 0.103 | 0.102 | 0.196 | 0.972 |
| LSTM | 5,000 | Near emissions | 0.532 | 0.511 | 0.511 | 0.522 | 0.597 |
| LSTM | 5,000 | Far emissions | 0.367 | 0.469 | 0.470 | 0.501 | 0.994 |
| Transformer | 5,000 | Near dynamics | 0.556 | 0.555 | 0.553 | 0.566 | 0.593 |
| Transformer | 5,000 | Far dynamics | 0.152 | 0.141 | 0.142 | 0.165 | 0.972 |
| Transformer | 5,000 | Near emissions | 0.515 | 0.515 | 0.515 | 0.516 | 0.597 |
| Transformer | 5,000 | Far emissions | 0.304 | 0.476 | 0.490 | 0.357 | 0.994 |
| LSTM | 100,000 | Near dynamics | 0.540 | 0.558 | 0.558 | 0.563 | 0.593 |
| LSTM | 100,000 | Far dynamics | 0.140 | 0.103 | 0.103 | 0.184 | 0.972 |
| LSTM | 100,000 | Near emissions | 0.489 | 0.517 | 0.517 | 0.527 | 0.597 |
| LSTM | 100,000 | Far emissions | 0.609 | 0.565 | 0.564 | 0.489 | 0.994 |
| Transformer | 100,000 | Near dynamics | 0.568 | 0.567 | 0.568 | 0.563 | 0.593 |
| Transformer | 100,000 | Far dynamics | 0.280 | 0.220 | 0.219 | 0.108 | 0.972 |
| Transformer | 100,000 | Near emissions | 0.544 | 0.534 | 0.534 | 0.521 | 0.597 |
| Transformer | 100,000 | Far emissions | 0.381 | 0.485 | 0.489 | 0.501 | 0.994 |

#### AUPRC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.538 | 0.547 | 0.547 | 0.550 | 0.584 |
| LSTM | 5,000 | Far dynamics | 0.376 | 0.320 | 0.320 | 0.342 | 0.974 |
| LSTM | 5,000 | Near emissions | 0.513 | 0.508 | 0.512 | 0.519 | 0.575 |
| LSTM | 5,000 | Far emissions | 0.454 | 0.483 | 0.484 | 0.511 | 0.990 |
| Transformer | 5,000 | Near dynamics | 0.549 | 0.539 | 0.539 | 0.560 | 0.584 |
| Transformer | 5,000 | Far dynamics | 0.330 | 0.328 | 0.328 | 0.334 | 0.974 |
| Transformer | 5,000 | Near emissions | 0.514 | 0.508 | 0.508 | 0.522 | 0.575 |
| Transformer | 5,000 | Far emissions | 0.379 | 0.452 | 0.464 | 0.416 | 0.990 |
| LSTM | 100,000 | Near dynamics | 0.548 | 0.547 | 0.547 | 0.553 | 0.584 |
| LSTM | 100,000 | Far dynamics | 0.331 | 0.320 | 0.320 | 0.338 | 0.974 |
| LSTM | 100,000 | Near emissions | 0.509 | 0.525 | 0.523 | 0.524 | 0.575 |
| LSTM | 100,000 | Far emissions | 0.576 | 0.544 | 0.538 | 0.515 | 0.990 |
| Transformer | 100,000 | Near dynamics | 0.553 | 0.552 | 0.550 | 0.553 | 0.584 |
| Transformer | 100,000 | Far dynamics | 0.366 | 0.349 | 0.348 | 0.320 | 0.974 |
| Transformer | 100,000 | Near emissions | 0.528 | 0.525 | 0.527 | 0.525 | 0.575 |
| Transformer | 100,000 | Far emissions | 0.468 | 0.507 | 0.509 | 0.523 | 0.990 |

#### FPR at 95% OOD recall

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 92.3% | 93.4% | 93.4% | 94.4% | 88.2% |
| LSTM | 5,000 | Far dynamics | 80.7% | 100.0% | 100.0% | 99.5% | 17.4% |
| LSTM | 5,000 | Near emissions | 91.0% | 95.8% | 95.9% | 94.5% | 88.0% |
| LSTM | 5,000 | Far emissions | 99.3% | 99.8% | 99.7% | 94.1% | 1.9% |
| Transformer | 5,000 | Near dynamics | 91.4% | 91.8% | 91.9% | 92.9% | 88.2% |
| Transformer | 5,000 | Far dynamics | 99.7% | 99.6% | 99.6% | 98.0% | 17.4% |
| Transformer | 5,000 | Near emissions | 93.7% | 94.9% | 94.8% | 93.9% | 88.0% |
| Transformer | 5,000 | Far emissions | 94.7% | 77.0% | 76.1% | 99.4% | 1.9% |
| LSTM | 100,000 | Near dynamics | 95.0% | 93.1% | 93.1% | 93.1% | 88.2% |
| LSTM | 100,000 | Far dynamics | 95.7% | 99.9% | 99.8% | 99.4% | 17.4% |
| LSTM | 100,000 | Near emissions | 96.9% | 95.9% | 95.6% | 94.2% | 88.0% |
| LSTM | 100,000 | Far emissions | 65.2% | 89.1% | 89.5% | 97.6% | 1.9% |
| Transformer | 100,000 | Near dynamics | 91.7% | 90.2% | 89.9% | 95.4% | 88.2% |
| Transformer | 100,000 | Far dynamics | 94.9% | 92.7% | 92.9% | 100.0% | 17.4% |
| Transformer | 100,000 | Near emissions | 90.9% | 91.0% | 91.7% | 96.4% | 88.0% |
| Transformer | 100,000 | Far emissions | 99.9% | 94.6% | 94.4% | 97.3% | 1.9% |

### Static Mess3, three-class

**Estimator quality.** BALD had the best learned mean AUROC at 0.453. The specification bound had the highest AUPRC (0.485 vs. 0.484 for BALD), and member entropy had the lowest FPR (86.9% vs. 88.7%).

**Shift and architecture.** Emissions were easier to detect under the high-BALD rule (AUROC 0.545 vs. 0.361 for dynamics). Far emissions reached 0.625 AUROC, while far dynamics scored 0.193 and rose to 0.807 when the score was reversed. The LSTM led the Transformer on all pooled BALD metrics, with AUROC 0.477 vs. 0.429.

**Training size and score direction.** Increasing $N$ raised pooled BALD AUROC from 0.449 to 0.457 and AUPRC from 0.476 to 0.492, and lowered FPR from 89.1% to 88.3%. The Transformer gained AUROC while the LSTM lost a little. The mean $\rho$ was −0.218, with −0.635 for far dynamics and +0.194 for far emissions. Far dynamics consistently put the more OOD-like prefixes at the low end of BALD.

#### AUROC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.528 | 0.521 | 0.520 | 0.530 | 0.594 |
| LSTM | 5,000 | Far dynamics | 0.253 | 0.380 | 0.385 | 0.168 | 0.955 |
| LSTM | 5,000 | Near emissions | 0.469 | 0.496 | 0.498 | 0.468 | 0.607 |
| LSTM | 5,000 | Far emissions | 0.679 | 0.281 | 0.274 | 0.583 | 0.995 |
| Transformer | 5,000 | Near dynamics | 0.531 | 0.541 | 0.532 | 0.536 | 0.594 |
| Transformer | 5,000 | Far dynamics | 0.132 | 0.332 | 0.351 | 0.139 | 0.955 |
| Transformer | 5,000 | Near emissions | 0.462 | 0.487 | 0.487 | 0.464 | 0.607 |
| Transformer | 5,000 | Far emissions | 0.533 | 0.281 | 0.276 | 0.641 | 0.995 |
| LSTM | 100,000 | Near dynamics | 0.521 | 0.526 | 0.525 | 0.534 | 0.594 |
| LSTM | 100,000 | Far dynamics | 0.197 | 0.377 | 0.378 | 0.148 | 0.955 |
| LSTM | 100,000 | Near emissions | 0.456 | 0.498 | 0.498 | 0.472 | 0.607 |
| LSTM | 100,000 | Far emissions | 0.714 | 0.289 | 0.284 | 0.588 | 0.995 |
| Transformer | 100,000 | Near dynamics | 0.535 | 0.529 | 0.528 | 0.537 | 0.594 |
| Transformer | 100,000 | Far dynamics | 0.189 | 0.392 | 0.400 | 0.124 | 0.955 |
| Transformer | 100,000 | Near emissions | 0.472 | 0.504 | 0.505 | 0.474 | 0.607 |
| Transformer | 100,000 | Far emissions | 0.574 | 0.325 | 0.315 | 0.574 | 0.995 |

#### AUPRC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.535 | 0.518 | 0.512 | 0.538 | 0.582 |
| LSTM | 5,000 | Far dynamics | 0.360 | 0.398 | 0.399 | 0.335 | 0.959 |
| LSTM | 5,000 | Near emissions | 0.485 | 0.493 | 0.493 | 0.491 | 0.590 |
| LSTM | 5,000 | Far emissions | 0.607 | 0.401 | 0.399 | 0.569 | 0.993 |
| Transformer | 5,000 | Near dynamics | 0.542 | 0.532 | 0.516 | 0.538 | 0.582 |
| Transformer | 5,000 | Far dynamics | 0.326 | 0.381 | 0.387 | 0.328 | 0.959 |
| Transformer | 5,000 | Near emissions | 0.484 | 0.490 | 0.483 | 0.483 | 0.590 |
| Transformer | 5,000 | Far emissions | 0.473 | 0.390 | 0.397 | 0.604 | 0.993 |
| LSTM | 100,000 | Near dynamics | 0.524 | 0.524 | 0.532 | 0.539 | 0.582 |
| LSTM | 100,000 | Far dynamics | 0.344 | 0.396 | 0.397 | 0.329 | 0.959 |
| LSTM | 100,000 | Near emissions | 0.480 | 0.494 | 0.499 | 0.493 | 0.590 |
| LSTM | 100,000 | Far emissions | 0.672 | 0.414 | 0.402 | 0.579 | 0.993 |
| Transformer | 100,000 | Near dynamics | 0.531 | 0.536 | 0.537 | 0.542 | 0.582 |
| Transformer | 100,000 | Far dynamics | 0.340 | 0.402 | 0.404 | 0.324 | 0.959 |
| Transformer | 100,000 | Near emissions | 0.494 | 0.504 | 0.503 | 0.496 | 0.590 |
| Transformer | 100,000 | Far emissions | 0.551 | 0.431 | 0.432 | 0.572 | 0.993 |

#### FPR at 95% OOD recall

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 96.0% | 90.3% | 90.3% | 96.1% | 89.0% |
| LSTM | 5,000 | Far dynamics | 94.9% | 71.7% | 71.2% | 99.4% | 26.3% |
| LSTM | 5,000 | Near emissions | 95.5% | 90.2% | 90.2% | 97.7% | 90.5% |
| LSTM | 5,000 | Far emissions | 63.2% | 96.0% | 96.0% | 89.7% | 1.9% |
| Transformer | 5,000 | Near dynamics | 94.8% | 89.8% | 89.8% | 94.3% | 89.0% |
| Transformer | 5,000 | Far dynamics | 99.9% | 79.5% | 77.5% | 99.4% | 26.3% |
| Transformer | 5,000 | Near emissions | 97.1% | 92.9% | 92.7% | 96.2% | 90.5% |
| Transformer | 5,000 | Far emissions | 71.5% | 92.6% | 92.4% | 78.2% | 1.9% |
| LSTM | 100,000 | Near dynamics | 93.9% | 91.1% | 91.1% | 95.3% | 89.0% |
| LSTM | 100,000 | Far dynamics | 95.2% | 72.1% | 71.8% | 99.8% | 26.3% |
| LSTM | 100,000 | Near emissions | 95.6% | 91.2% | 91.2% | 97.7% | 90.5% |
| LSTM | 100,000 | Far emissions | 51.3% | 96.3% | 96.3% | 88.4% | 1.9% |
| Transformer | 100,000 | Near dynamics | 94.6% | 92.3% | 92.1% | 94.1% | 89.0% |
| Transformer | 100,000 | Far dynamics | 98.0% | 70.5% | 69.8% | 100.0% | 26.3% |
| Transformer | 100,000 | Near emissions | 95.6% | 91.2% | 91.0% | 97.8% | 90.5% |
| Transformer | 100,000 | Far emissions | 81.8% | 87.9% | 87.5% | 95.2% | 1.9% |

### Anchored Gaussian

**Estimator quality.** BALD led the learned scores on all three pooled metrics (0.598 AUROC, 0.591 AUPRC, and 79.6% FPR). The oracle LLR averaged 0.950 AUROC.

**Shift and architecture.** BALD ranked dynamics better than emissions (0.640 vs. 0.557 AUROC). Far dynamics had higher AUROC than far emissions (0.736 vs. 0.617), while far emissions had lower FPR (54.0% vs. 74.5%). The LSTM had the best pooled BALD metrics, with AUROC 0.610 vs. 0.587 for the Transformer. The Transformer held a small AUROC advantage at 5,000 episodes.

**Training size and score direction.** More episodes improved pooled BALD AUROC from 0.564 to 0.633, with AUPRC rising from 0.569 to 0.613 and FPR falling from 80.6% to 78.7%. The mean $\rho$ was +0.197 and 13 of 16 comparisons had a positive correlation. Far dynamics had $\rho=+0.383$ on average. Far emissions could still reverse the ranking. At 5,000 episodes, the LSTM's far-emissions AUROC went from 0.191 to 0.809 when BALD was reversed.

#### AUROC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.624 | 0.611 | 0.611 | 0.538 | 0.879 |
| LSTM | 5,000 | Far dynamics | 0.913 | 0.813 | 0.803 | 0.664 | 1.000 |
| LSTM | 5,000 | Near emissions | 0.501 | 0.492 | 0.492 | 0.503 | 0.922 |
| LSTM | 5,000 | Far emissions | 0.191 | 0.014 | 0.014 | 0.399 | 1.000 |
| Transformer | 5,000 | Near dynamics | 0.492 | 0.527 | 0.528 | 0.540 | 0.879 |
| Transformer | 5,000 | Far dynamics | 0.594 | 0.742 | 0.746 | 0.715 | 1.000 |
| Transformer | 5,000 | Near emissions | 0.486 | 0.468 | 0.467 | 0.514 | 0.922 |
| Transformer | 5,000 | Far emissions | 0.712 | 0.005 | 0.004 | 0.045 | 1.000 |
| LSTM | 100,000 | Near dynamics | 0.522 | 0.538 | 0.538 | 0.534 | 0.879 |
| LSTM | 100,000 | Far dynamics | 0.703 | 0.784 | 0.784 | 0.704 | 1.000 |
| LSTM | 100,000 | Near emissions | 0.531 | 0.484 | 0.483 | 0.505 | 0.922 |
| LSTM | 100,000 | Far emissions | 0.891 | 0.081 | 0.038 | 0.286 | 1.000 |
| Transformer | 100,000 | Near dynamics | 0.534 | 0.546 | 0.546 | 0.532 | 0.879 |
| Transformer | 100,000 | Far dynamics | 0.735 | 0.787 | 0.788 | 0.708 | 1.000 |
| Transformer | 100,000 | Near emissions | 0.472 | 0.476 | 0.476 | 0.496 | 0.922 |
| Transformer | 100,000 | Far emissions | 0.673 | 0.013 | 0.011 | 0.122 | 1.000 |

#### AUPRC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.612 | 0.576 | 0.571 | 0.523 | 0.880 |
| LSTM | 5,000 | Far dynamics | 0.905 | 0.737 | 0.692 | 0.652 | 1.000 |
| LSTM | 5,000 | Near emissions | 0.518 | 0.491 | 0.491 | 0.500 | 0.925 |
| LSTM | 5,000 | Far emissions | 0.346 | 0.308 | 0.308 | 0.414 | 1.000 |
| Transformer | 5,000 | Near dynamics | 0.507 | 0.542 | 0.538 | 0.527 | 0.880 |
| Transformer | 5,000 | Far dynamics | 0.559 | 0.717 | 0.726 | 0.683 | 1.000 |
| Transformer | 5,000 | Near emissions | 0.529 | 0.505 | 0.497 | 0.512 | 0.925 |
| Transformer | 5,000 | Far emissions | 0.572 | 0.307 | 0.307 | 0.311 | 1.000 |
| LSTM | 100,000 | Near dynamics | 0.524 | 0.537 | 0.539 | 0.525 | 0.880 |
| LSTM | 100,000 | Far dynamics | 0.677 | 0.740 | 0.742 | 0.683 | 1.000 |
| LSTM | 100,000 | Near emissions | 0.523 | 0.503 | 0.500 | 0.504 | 0.925 |
| LSTM | 100,000 | Far emissions | 0.891 | 0.316 | 0.310 | 0.369 | 1.000 |
| Transformer | 100,000 | Near dynamics | 0.546 | 0.537 | 0.534 | 0.525 | 0.880 |
| Transformer | 100,000 | Far dynamics | 0.699 | 0.738 | 0.740 | 0.686 | 1.000 |
| Transformer | 100,000 | Near emissions | 0.499 | 0.500 | 0.499 | 0.499 | 0.925 |
| Transformer | 100,000 | Far emissions | 0.547 | 0.308 | 0.307 | 0.324 | 1.000 |

#### FPR at 95% OOD recall

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 91.8% | 91.7% | 91.7% | 93.8% | 50.5% |
| LSTM | 5,000 | Far dynamics | 35.7% | 43.8% | 43.8% | 87.9% | 0.0% |
| LSTM | 5,000 | Near emissions | 96.1% | 97.9% | 97.9% | 93.8% | 37.0% |
| LSTM | 5,000 | Far emissions | 90.2% | 99.9% | 99.9% | 95.2% | 0.0% |
| Transformer | 5,000 | Near dynamics | 97.8% | 95.0% | 95.0% | 94.2% | 50.5% |
| Transformer | 5,000 | Far dynamics | 97.3% | 72.7% | 71.8% | 79.8% | 0.0% |
| Transformer | 5,000 | Near emissions | 97.2% | 98.4% | 98.4% | 94.1% | 37.0% |
| Transformer | 5,000 | Far emissions | 39.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| LSTM | 100,000 | Near dynamics | 92.5% | 93.3% | 93.3% | 93.8% | 50.5% |
| LSTM | 100,000 | Far dynamics | 84.2% | 70.2% | 70.2% | 84.4% | 0.0% |
| LSTM | 100,000 | Near emissions | 94.2% | 96.9% | 96.9% | 94.3% | 37.0% |
| LSTM | 100,000 | Far emissions | 36.7% | 99.9% | 100.0% | 98.3% | 0.0% |
| Transformer | 100,000 | Near dynamics | 94.5% | 93.0% | 92.8% | 95.0% | 50.5% |
| Transformer | 100,000 | Far dynamics | 80.7% | 62.2% | 61.9% | 83.0% | 0.0% |
| Transformer | 100,000 | Near emissions | 96.5% | 98.6% | 98.7% | 94.9% | 37.0% |
| Transformer | 100,000 | Far emissions | 50.0% | 100.0% | 100.0% | 100.0% | 0.0% |

### Static Gaussian, dynamics-only

**Estimator quality.** BALD led the learned scores at 0.488 AUROC, 0.484 AUPRC, and 87.5% FPR. Both entropy scores averaged 0.351 AUROC with high values treated as OOD. Reversing either entropy score raised its mean AUROC to 0.649.

**Shift and architecture.** Dynamics had a small BALD AUROC advantage over emissions (0.496 vs. 0.480). The recall-specific comparison favored far emissions. Their FPR was 70.3%, compared with 90.8% for far dynamics. The LSTM led the Transformer on all three pooled BALD metrics, with AUROC 0.494 vs. 0.481.

**Training size and score direction.** With more episodes, pooled BALD AUROC and AUPRC rose from 0.441 and 0.464 to 0.534 and 0.504, and FPR fell from 90.8% to 84.1%. The mean $\rho$ was +0.058 with a positive sign in nine of 16 comparisons. In the 100,000-episode LSTM far-emissions comparison, BALD separated ID from OOD with AUROC 0.732 and pooled $\rho=+0.362$. Among OOD prefixes alone, its correlation with the oracle LLR was −0.845, so the two rankings answer different questions.

#### AUROC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.526 | 0.517 | 0.517 | 0.509 | 0.544 |
| LSTM | 5,000 | Far dynamics | 0.466 | 0.315 | 0.314 | 0.307 | 0.878 |
| LSTM | 5,000 | Near emissions | 0.515 | 0.515 | 0.515 | 0.517 | 0.599 |
| LSTM | 5,000 | Far emissions | 0.261 | 0.034 | 0.034 | 0.089 | 0.999 |
| Transformer | 5,000 | Near dynamics | 0.523 | 0.525 | 0.525 | 0.498 | 0.544 |
| Transformer | 5,000 | Far dynamics | 0.475 | 0.406 | 0.406 | 0.307 | 0.878 |
| Transformer | 5,000 | Near emissions | 0.513 | 0.515 | 0.515 | 0.511 | 0.599 |
| Transformer | 5,000 | Far emissions | 0.253 | 0.009 | 0.009 | 0.121 | 0.999 |
| LSTM | 100,000 | Near dynamics | 0.502 | 0.515 | 0.515 | 0.509 | 0.544 |
| LSTM | 100,000 | Far dynamics | 0.418 | 0.299 | 0.299 | 0.325 | 0.878 |
| LSTM | 100,000 | Near emissions | 0.532 | 0.514 | 0.514 | 0.515 | 0.599 |
| LSTM | 100,000 | Far emissions | 0.732 | 0.060 | 0.059 | 0.088 | 0.999 |
| Transformer | 100,000 | Near dynamics | 0.524 | 0.521 | 0.521 | 0.510 | 0.544 |
| Transformer | 100,000 | Far dynamics | 0.531 | 0.317 | 0.316 | 0.326 | 0.878 |
| Transformer | 100,000 | Near emissions | 0.507 | 0.516 | 0.517 | 0.516 | 0.599 |
| Transformer | 100,000 | Far emissions | 0.526 | 0.034 | 0.034 | 0.083 | 0.999 |

#### AUPRC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.518 | 0.516 | 0.515 | 0.514 | 0.534 |
| LSTM | 5,000 | Far dynamics | 0.488 | 0.414 | 0.413 | 0.413 | 0.875 |
| LSTM | 5,000 | Near emissions | 0.510 | 0.519 | 0.520 | 0.521 | 0.584 |
| LSTM | 5,000 | Far emissions | 0.361 | 0.311 | 0.311 | 0.321 | 0.999 |
| Transformer | 5,000 | Near dynamics | 0.512 | 0.512 | 0.513 | 0.509 | 0.534 |
| Transformer | 5,000 | Far dynamics | 0.454 | 0.427 | 0.431 | 0.405 | 0.875 |
| Transformer | 5,000 | Near emissions | 0.509 | 0.513 | 0.512 | 0.512 | 0.584 |
| Transformer | 5,000 | Far emissions | 0.362 | 0.307 | 0.307 | 0.327 | 0.999 |
| LSTM | 100,000 | Near dynamics | 0.496 | 0.519 | 0.518 | 0.512 | 0.534 |
| LSTM | 100,000 | Far dynamics | 0.452 | 0.410 | 0.410 | 0.424 | 0.875 |
| LSTM | 100,000 | Near emissions | 0.514 | 0.517 | 0.517 | 0.517 | 0.584 |
| LSTM | 100,000 | Far emissions | 0.584 | 0.316 | 0.316 | 0.321 | 0.999 |
| Transformer | 100,000 | Near dynamics | 0.512 | 0.525 | 0.527 | 0.514 | 0.534 |
| Transformer | 100,000 | Far dynamics | 0.500 | 0.416 | 0.417 | 0.424 | 0.875 |
| Transformer | 100,000 | Near emissions | 0.504 | 0.519 | 0.520 | 0.519 | 0.584 |
| Transformer | 100,000 | Far emissions | 0.467 | 0.311 | 0.311 | 0.320 | 0.999 |

#### FPR at 95% OOD recall

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 92.3% | 95.2% | 95.0% | 96.1% | 92.6% |
| LSTM | 5,000 | Far dynamics | 97.9% | 99.7% | 99.7% | 99.7% | 47.4% |
| LSTM | 5,000 | Near emissions | 92.1% | 96.0% | 96.0% | 95.2% | 89.3% |
| LSTM | 5,000 | Far emissions | 87.1% | 99.0% | 99.0% | 97.3% | 0.6% |
| Transformer | 5,000 | Near dynamics | 93.8% | 92.4% | 92.3% | 95.5% | 92.6% |
| Transformer | 5,000 | Far dynamics | 83.5% | 92.1% | 92.2% | 99.6% | 47.4% |
| Transformer | 5,000 | Near emissions | 94.0% | 96.9% | 96.9% | 94.8% | 89.3% |
| Transformer | 5,000 | Far emissions | 85.7% | 100.0% | 100.0% | 95.4% | 0.6% |
| LSTM | 100,000 | Near dynamics | 96.1% | 96.5% | 96.5% | 96.4% | 92.6% |
| LSTM | 100,000 | Far dynamics | 98.0% | 99.8% | 99.8% | 99.7% | 47.4% |
| LSTM | 100,000 | Near emissions | 96.1% | 95.4% | 95.4% | 95.1% | 89.3% |
| LSTM | 100,000 | Far emissions | 30.3% | 96.2% | 96.2% | 97.0% | 0.6% |
| Transformer | 100,000 | Near dynamics | 95.3% | 95.7% | 95.6% | 95.7% | 92.6% |
| Transformer | 100,000 | Far dynamics | 84.0% | 99.6% | 99.6% | 99.6% | 47.4% |
| Transformer | 100,000 | Near emissions | 95.0% | 95.2% | 95.2% | 95.0% | 89.3% |
| Transformer | 100,000 | Far emissions | 77.9% | 98.8% | 98.8% | 97.2% | 0.6% |

### Static Gaussian, mean-separated

**Estimator quality.** BALD led the learned scores on all three pooled metrics (0.564 AUROC, 0.573 AUPRC, and 91.1% FPR). At 100,000 episodes, the LSTM reached 0.916 AUROC and 0.934 AUPRC on far emissions. Its FPR at 95% recall was still 56.0%.

**Shift and architecture.** Emissions were easier than dynamics with high BALD (mean AUROC 0.655 vs. 0.472), driven by far emissions at 0.812 AUROC, 0.843 AUPRC, and 77.3% FPR. Both near shifts were near chance by AUROC. The LSTM led the Transformer on all three pooled BALD metrics, with AUROC 0.577 vs. 0.551.

**Training size and score direction.** With more episodes, the LSTM gained AUROC and the Transformer lost it. Pooled AUROC changed from 0.565 to 0.562, AUPRC fell from 0.578 to 0.567, and FPR improved from 93.0% to 89.2%. The mean $\rho$ was +0.108. All four far-emissions correlations were positive, averaging +0.597, and all four far-dynamics correlations were negative, averaging −0.111.

#### AUROC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.498 | 0.511 | 0.511 | 0.514 | 0.619 |
| LSTM | 5,000 | Far dynamics | 0.430 | 0.464 | 0.465 | 0.485 | 0.952 |
| LSTM | 5,000 | Near emissions | 0.497 | 0.502 | 0.502 | 0.507 | 0.634 |
| LSTM | 5,000 | Far emissions | 0.829 | 0.591 | 0.583 | 0.496 | 0.997 |
| Transformer | 5,000 | Near dynamics | 0.503 | 0.510 | 0.510 | 0.513 | 0.619 |
| Transformer | 5,000 | Far dynamics | 0.448 | 0.466 | 0.467 | 0.482 | 0.952 |
| Transformer | 5,000 | Near emissions | 0.497 | 0.499 | 0.499 | 0.507 | 0.634 |
| Transformer | 5,000 | Far emissions | 0.822 | 0.611 | 0.601 | 0.476 | 0.997 |
| LSTM | 100,000 | Near dynamics | 0.489 | 0.512 | 0.512 | 0.514 | 0.619 |
| LSTM | 100,000 | Far dynamics | 0.449 | 0.477 | 0.478 | 0.484 | 0.952 |
| LSTM | 100,000 | Near emissions | 0.504 | 0.503 | 0.503 | 0.506 | 0.634 |
| LSTM | 100,000 | Far emissions | 0.916 | 0.498 | 0.490 | 0.474 | 0.997 |
| Transformer | 100,000 | Near dynamics | 0.501 | 0.512 | 0.512 | 0.512 | 0.619 |
| Transformer | 100,000 | Far dynamics | 0.460 | 0.477 | 0.478 | 0.482 | 0.952 |
| Transformer | 100,000 | Near emissions | 0.499 | 0.505 | 0.505 | 0.506 | 0.634 |
| Transformer | 100,000 | Far emissions | 0.680 | 0.584 | 0.582 | 0.481 | 0.997 |

#### AUPRC

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 0.499 | 0.514 | 0.515 | 0.512 | 0.619 |
| LSTM | 5,000 | Far dynamics | 0.453 | 0.473 | 0.474 | 0.491 | 0.953 |
| LSTM | 5,000 | Near emissions | 0.496 | 0.507 | 0.508 | 0.514 | 0.623 |
| LSTM | 5,000 | Far emissions | 0.855 | 0.625 | 0.610 | 0.486 | 0.997 |
| Transformer | 5,000 | Near dynamics | 0.505 | 0.516 | 0.516 | 0.514 | 0.619 |
| Transformer | 5,000 | Far dynamics | 0.456 | 0.472 | 0.473 | 0.488 | 0.953 |
| Transformer | 5,000 | Near emissions | 0.496 | 0.506 | 0.507 | 0.516 | 0.623 |
| Transformer | 5,000 | Far emissions | 0.863 | 0.683 | 0.667 | 0.465 | 0.997 |
| LSTM | 100,000 | Near dynamics | 0.483 | 0.520 | 0.519 | 0.514 | 0.619 |
| LSTM | 100,000 | Far dynamics | 0.452 | 0.498 | 0.499 | 0.492 | 0.953 |
| LSTM | 100,000 | Near emissions | 0.501 | 0.508 | 0.508 | 0.516 | 0.623 |
| LSTM | 100,000 | Far emissions | 0.934 | 0.464 | 0.458 | 0.465 | 0.997 |
| Transformer | 100,000 | Near dynamics | 0.493 | 0.511 | 0.512 | 0.513 | 0.619 |
| Transformer | 100,000 | Far dynamics | 0.465 | 0.487 | 0.487 | 0.489 | 0.953 |
| Transformer | 100,000 | Near emissions | 0.490 | 0.506 | 0.508 | 0.515 | 0.623 |
| Transformer | 100,000 | Far emissions | 0.719 | 0.652 | 0.649 | 0.473 | 0.997 |

#### FPR at 95% OOD recall

| Architecture | Training episodes | OOD shift | BALD | Total entropy | Member entropy | Specification bound | Oracle LLR |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM | 5,000 | Near dynamics | 96.8% | 96.0% | 96.0% | 95.9% | 92.0% |
| LSTM | 5,000 | Far dynamics | 96.8% | 96.0% | 96.0% | 96.5% | 23.4% |
| LSTM | 5,000 | Near emissions | 94.6% | 96.0% | 96.0% | 96.1% | 88.9% |
| LSTM | 5,000 | Far emissions | 81.7% | 93.1% | 93.6% | 94.6% | 1.9% |
| Transformer | 5,000 | Near dynamics | 96.2% | 95.5% | 95.5% | 95.7% | 92.0% |
| Transformer | 5,000 | Far dynamics | 96.6% | 95.5% | 95.5% | 96.3% | 23.4% |
| Transformer | 5,000 | Near emissions | 96.3% | 95.7% | 95.6% | 96.3% | 88.9% |
| Transformer | 5,000 | Far emissions | 85.1% | 93.3% | 93.3% | 94.0% | 1.9% |
| LSTM | 100,000 | Near dynamics | 95.0% | 95.8% | 95.8% | 95.7% | 92.0% |
| LSTM | 100,000 | Far dynamics | 94.6% | 96.6% | 96.6% | 96.4% | 23.4% |
| LSTM | 100,000 | Near emissions | 94.1% | 96.6% | 96.6% | 96.3% | 88.9% |
| LSTM | 100,000 | Far emissions | 56.0% | 94.7% | 94.7% | 95.7% | 1.9% |
| Transformer | 100,000 | Near dynamics | 95.6% | 95.8% | 95.8% | 95.6% | 92.0% |
| Transformer | 100,000 | Far dynamics | 95.8% | 96.1% | 96.1% | 96.3% | 23.4% |
| Transformer | 100,000 | Near emissions | 95.9% | 96.6% | 96.6% | 96.0% | 88.9% |
| Transformer | 100,000 | Far emissions | 86.5% | 92.9% | 92.9% | 94.5% | 1.9% |

## Cross-process review

### Best detector and AUROC symmetry

These results average the 112 Full-ID near/far comparisons from the per-process tables. With ties counted as half, an AUROC of $A$ becomes $1-A$ if the positive class is swapped. Equivalently, keeping OOD positive and negating the score changes the detector rule to flag **low scores**. The low-score AUPRC and FPR were recomputed from the negated per-prefix scores.

| Detector | AUROC, high scores | AUROC, low scores | AUROC, better sign per comparison | AUPRC, high / low | FPR, high / low |
|---|---:|---:|---:|---:|---:|
| BALD | 0.496 | 0.504 | 0.604 | 0.510 / 0.509 | 88.2% / 86.5% |
| Total predictive entropy | 0.454 | 0.546 | 0.629 | 0.494 / 0.553 | 89.8% / 83.2% |
| Mean member entropy | 0.454 | 0.546 | 0.629 | 0.494 / 0.554 | 89.7% / 83.0% |
| Specification lower bound | 0.456 | 0.544 | 0.612 | 0.492 / 0.554 | 94.0% / 85.8% |
| Oracle LLR | 0.816 | 0.184 | 0.816 | 0.811 / 0.359 | 45.6% / 99.0% |

The shift-aware oracle LLR led on all three metrics. With high scores flagged, BALD had the best pooled means among learned detectors and AUROC near chance. With a single low-score rule across the suite, the two entropy scores reached about 0.546 AUROC, and mean member entropy had the lowest learned FPR at 83.0%. The better-sign column averages $\max(A,1-A)$ after choosing the sign separately for each comparison using its test labels. It shows the ranking signal available in hindsight. The entropy scores led that comparison at 0.629, followed by the specification bound at 0.612 and BALD at 0.604.

### Which direction indicates OOD?

Mean OOD BALD exceeded mean ID BALD in **66 of 112** comparisons. The prefix-level rank correlation with the oracle LLR was positive in **61 of 112**, with mean $\rho=+0.019$. The mean correlations for total entropy, member entropy, and the specification bound were **−0.051**, **−0.051**, and **−0.070**, respectively. The direction varies with both process and shift. Higher BALD tracked OOD likelihood more clearly in anchored Gaussian, lower BALD tracked it under far dynamics in all three static Mess3 variants, and higher BALD tracked it under far emissions in the mean-separated static Gaussian.

### Dynamics versus emissions

With the original high-BALD rule, emissions were easier overall by AUROC (**0.522 vs. 0.470**) and FPR (**85.5% vs. 90.8%**). The oracle also separated emissions slightly better (**0.828 vs. 0.803**). When score direction was chosen separately in hindsight, BALD's mean AUROC was **0.601 for emissions** and **0.607 for dynamics**. The aggregate difference depends strongly on score direction. Both anchored processes favored dynamics by mean high-BALD AUROC. Four of the five static processes favored emissions, with the dynamics-only static Gaussian as the exception.

### Anchored versus static processes

The strongest difference was on dynamics shifts. High-BALD AUROC averaged **0.594 for anchored** processes and **0.421 for static** processes. With the better sign chosen per comparison, the corresponding means were **0.604 and 0.608**. For emissions, original AUROC was **0.506 anchored vs. 0.528 static**. Thus dynamics discrimination had similar ranking strength in the two tracks once direction was allowed to vary, even though their high-score rules behaved differently.

The matched-$t=32$ controls retain the anchored advantage on dynamics in both families. The table averages architectures, training sizes, and near/far shifts at equal ensemble size.

| Family | Dynamics AUROC, anchored / static | Emissions AUROC, anchored / static |
|---|---:|---:|
| Mess3 | 0.548 / 0.378 | 0.456 / 0.501 |
| Gaussian | 0.650 / 0.416 | 0.550 / 0.456 |

Matching prefix length leaves different emission patterns in the two families. It also preserves each task's target head and configured lookahead, so these contrasts describe the tested processes at a common length.

## Canonical outputs

The Martin suite is at `/shared/home/fedor.chernogorskii/agent/art/sea_hmm/sea-hmm-exp6/suites/exp6-v1`. The per-shift scores are in `metrics.csv`. The distance estimates and all Monte Carlo intervals are in `calibration.csv`, and the disagreement–divergence plots are under `figures/`. The remaining tables are `severity.csv`, `distance_correlations.csv`, `hard_id_contrasts.csv`, `architecture_gaps.csv`, `architecture_interactions.csv`, `architecture_interactions_by_track.csv`, and `matched_tracks.csv`.

# Experiment 5 — BALD, oracle excess risk, and ensemble size

**Martin suite `exp5-v1`** · **Completed 10 December 2026 at 22:47 Muscat time** · Training array `107951` · Report job `107952`

BALD ranked prefixes more closely to average member excess risk than to ensemble excess risk, and its mean underestimated average member risk in all 96 full-pool test cells. Increasing the training cohort improved the pooled rank correlation with average member risk from **0.345 to 0.651**. The validation rule selected **20 members in seven cells** and fell back to **40 in the other 89**.

## Design and completion

The run trained LSTM and Transformer pools of 40 members on eight base processes at each of six training sizes. Training cohorts were nested within each process. The evaluation used the configured prefix length and fixed validation and test cohorts of 1,024 prefixes each. For each size below 40, the same 100 sampled member subsets were evaluated on both splits. The full pool was evaluated once per split. [Experiment design](02batch_exp_09_12.md) · [Evaluation code](../../../src/sea_hmm/experiments/exp5.py)

All four array tasks, all eight training steps, and the report job completed with exit code zero. The resumed array ran for **11 h 05 min** and the report took **1 h 10 min**. The suite contains **3,840 checkpoints** across the 96 expected cells, 1,344 summary rows, 115,392 subset rows, and 16 risk-ratio plots. The member paths in the selection manifest were unique, and independent recomputation from the validation table reproduced all 96 selections.

## H5.1 — Training size, risk, and bias

Oracle ensemble risk is the KL divergence from the exact target posterior to the mean prediction. Average member risk averages that divergence over individual predictions. BALD measures disagreement among those predictions.

**Full-pool test results at $M=40$.** Each entry averages the 16 process–architecture cells equally. Risks, BALD, and signed errors are in nats. Signed error is BALD minus the corresponding oracle risk.

| Training episodes | BALD | Ensemble risk | Avg. member risk | Error vs. ensemble | Error vs. member | Spearman vs. ensemble | Spearman vs. member | Ensemble risk / BALD¹ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 0.02286 | 0.08922 | 0.11397 | −0.06636 | −0.09111 | 0.149 | 0.345 | 3.90 |
| 500 | 0.01391 | 0.06951 | 0.08476 | −0.05559 | −0.07085 | 0.187 | 0.378 | 5.00 |
| 1,000 | 0.01350 | 0.05710 | 0.07159 | −0.04360 | −0.05809 | 0.256 | 0.443 | 4.23 |
| 5,000 | 0.00822 | 0.02503 | 0.03349 | −0.01681 | −0.02527 | 0.394 | 0.615 | 3.04 |
| 20,000 | 0.00518 | 0.00561 | 0.01084 | −0.00043 | −0.00566 | 0.342 | 0.631 | 1.08 |
| 100,000 | 0.00342 | 0.00255 | 0.00602 | +0.00086 | −0.00260 | 0.318 | 0.651 | 0.75 |

¹ Ratio of the pooled means. The canonical plots show the ratios separately by process, architecture, and $M$.

Both average member risk and BALD declined between $N=200$ and $N=100{,}000$ in every process–architecture pair. Across the 16 full-pool log–log fits, the median decay exponent was **0.498** for average member risk and **0.312** for BALD. Median log-scale $R^2$ was **0.964** and **0.777**, respectively. The weakest BALD fit had $R^2=0.134$, so the evidence for power-law scaling varies across cases.

At $N=200$, pooled ensemble risk was 3.90 times pooled BALD, so substantial oracle error remained after member averaging. At $N=100{,}000$, that ratio was 0.75, while BALD still underestimated average member risk in every cell. The largest cohort also showed substantial variation in ranking. BALD had member-risk Spearman correlations of **0.989** for the emission-smoothed static Mess3 Transformer and **−0.456** for the anchored Mess3 LSTM. These comparisons describe the tested training sizes and do not establish an asymptotic bias floor.

## H5.2 — Subset variance and validation selection

![Ensemble excess risk divided by BALD across training sizes for ensembles of 2, 3, 5, 8, 12, 20, and 40 members](figures/exp05-ensemble-risk-over-bald.svg)

Each point divides the pooled mean test ensemble risk by the pooled mean BALD, weighting the 16 process–architecture cells equally. Both axes are logarithmic. At 100,000 training episodes, the ratio is 2.44 for two members and falls below 1 for ensembles of eight or more.

The log–log slope of prefix-averaged BALD variance after dividing by the finite-pool factor $1-M/40$ had a median of **−0.699** across the 96 test cells, with an interquartile range of **−0.738 to −0.640**. The typical slope was shallower than the predicted $-1$. The fit used $M=2$ through $M=20$. At $M=40$ there is only one possible subset.

Pooled test rank correlation with member risk rose from **0.468 at $M=5$** to **0.501 at $M=12$** and **0.510 at $M=40$**. Validation variability remained above the 5% threshold in most cells, even where rank correlation nearly reached its full-pool value.

| Members | Median validation BALD CV | Cells below 5% CV, out of 96 | Cells reaching 98% of reference, out of 86¹ | Cells meeting both | Mean test Spearman vs. member |
|---:|---:|---:|---:|---:|---:|
| 2 | 52.4% | 0 | 11 | 0 | 0.353 |
| 3 | 40.3% | 0 | 15 | 0 | 0.423 |
| 5 | 27.2% | 0 | 19 | 0 | 0.468 |
| 8 | 19.5% | 0 | 30 | 0 | 0.490 |
| 12 | 14.8% | 1 | 37 | 0 | 0.501 |
| 20 | 9.6% | 9 | 51 | 7 | 0.506 |

¹ The reference is the full-pool validation Spearman correlation with average member risk. The denominator includes the 86 cells with a positive, defined reference.

The seven qualifying cells all used a static Mess3 Transformer. Of the 89 full-pool fallbacks, 79 had a positive reference but no qualifying smaller size, and ten had a nonpositive or undefined reference. No cell selected $M$ between 5 and 12 under the specified rule.

| Static Mess3 Transformer | Training episodes | Selected $M$ | Validation BALD CV | Test Spearman vs. member | Test Spearman vs. ensemble |
|---|---:|---:|---:|---:|---:|
| Emission-smoothed | 5,000 | 20 | 3.4% | 0.783 | 0.541 |
| Transition-smoothed | 5,000 | 20 | 3.7% | 0.759 | 0.461 |
| Three-class control | 5,000 | 20 | 3.8% | 0.890 | 0.652 |
| Emission-smoothed | 20,000 | 20 | 2.9% | 0.943 | 0.660 |
| Transition-smoothed | 20,000 | 20 | 4.0% | 0.922 | 0.594 |
| Three-class control | 20,000 | 20 | 4.0% | 0.959 | 0.737 |
| Transition-smoothed | 100,000 | 20 | 4.8% | 0.945 | 0.489 |

The subset draws reuse one trained pool per cell and each process has one fixed set of training and held-out cohorts. The variance and rank comparisons describe these pools and cohorts.

## Canonical outputs

The Martin suite is at `/shared/home/fedor.chernogorskii/agent/art/sea_hmm/sea-hmm-exp5/suites/exp5-v1`. It contains `metrics.csv` and `subsets.csv` for the complete $N$ by $M$ grid, `scaling.csv` and `saturation.csv` for the fits, `selected.csv` and `selection.json` for the validation selections and corresponding test scores, and the process-specific plots under `figures/`.

# Predictor selection

**Pick an LSTM for CpG, Mess3, and both static Gaussians. Pick a Transformer for anchored Gaussian regime switching.** This is a Stage 2 prediction result from Nils (`predictor-full-20261130-1926`). All finalists missed the SEA rank gate. KL averages the prefix and clarified validation views in units of 10⁻³ nats, with mean ± SD across three model seeds.

## Oracle metrics by lookahead horizon

Stage 1 used 5,000 prefixes per setup. Each horizon cell shows **mean oracle gain in nats / percentage of mean specification uncertainty recovered**. Bold marks the horizon chosen by Stage 2 validation KL. Mean specification uncertainty, its IQR, and the residual share are measured at the prefix and therefore shared across horizons. Source is `production-v1/oracle.csv`. [Oracle provenance](../../../cfg/selection.yaml)

| Data-generating setup | Prefix `t` | Anchor Δ | Spec. mean (nats) | Spec. IQR (nats) | Residual share | `k=1` | `k=2` | `k=4` | `k=8` | `k=16` | `k=32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anchored CpG | 16 | −2 | 1.058 | 0.102 | 40.3% | 0.0264 / 2.50% | 0.9344 / 88.35% | 0.9425 / 89.11% | **0.9562 / 90.41%** | 0.9751 / 92.20% | 0.9931 / 93.89% |
| Anchored Gaussian | 128 | −4 | 0.183 | 0.029 | 69.7% | 0.0215 / 11.74% | 0.0485 / 26.45% | 0.1267 / 69.10% | 0.1545 / 84.25% | **0.1549 / 84.45%** | 0.1549 / 84.45% |
| Anchored Mess3 | 32 | −2 | 0.283 | 0.085 | 69.3% | 0.0705 / 24.91% | 0.1696 / 59.92% | 0.2177 / 76.92% | 0.2211 / 78.12% | 0.2211 / 78.13% | **0.2211 / 78.13%** |
| Static Gaussian, mean separation 0.5 | 8 | — | 0.350 | 0.229 | 60.1% | 0.0168 / 4.81% | 0.0324 / 9.27% | 0.0603 / 17.23% | 0.1069 / 30.56% | 0.1757 / 50.22% | **0.2571 / 73.49%** |
| Static Gaussian, dynamics only | 8 | — | 0.474 | 0.127 | 52.7% | 0.0119 / 2.51% | **0.0233 / 4.91%** | 0.0444 / 9.38% | 0.0817 / 17.26% | 0.1416 / 29.89% | 0.2264 / 47.82% |

Anchored Gaussian and Mess3 reach nearly all their measured gain by `k=8`. Both static mixtures keep gaining through `k=32` and stay below the 80% oracle threshold. For dynamics-only Gaussian, the lowest-KL horizon `k=2` recovers just 4.91% of specification uncertainty.

## Best data-generating setup for each process

The chosen lookahead gives the lowest finalist KL across both architectures. A negative anchor displacement places the anchor after the prefix. CpG also passes the oracle gates at the shorter `k=2`.

| Construction | Process | Catalog ID | Prefix `t` | Lookahead `k` | Displacement Δ | Prior oracle gates |
|---|---|---|---:|---:|---:|---|
| Anchored | CpG island | `a-cpg` | 16 | 8 | −2 | Pass |
| Anchored | Gaussian regime switching | `a-gaussian` | 128 | 16 | −4 | Exploratory, specification IQR |
| Anchored | Mess3 | `a-mess3` | 32 | 32 | −2 | Exploratory, specification IQR |
| Static | Gaussian mean separation 0.5 | `b4-separation-0.5` | 8 | 32 | — | Exploratory, lookahead gain |
| Static | Gaussian dynamics only | `b5-dynamics` | 8 | 2 | — | Exploratory, lookahead gain |

## Best Transformer setup for each process

Each architecture table uses that architecture’s lowest-KL finalist over the five horizons. Shape is layers × width. LR is learning rate and WD is weight decay.

| Process | `k` | Shape | Heads / FFN | Positions / attention | Dropout | Optimizer / schedule | LR | WD | KL |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|
| CpG | 2 | 6 × 32 | 2 / 128 | RoPE / full | 0 | Adam / cosine warmup | 3e-4 | 1e-4 | 4.10 ± 0.50 |
| Anchored Gaussian | 16 | 4 × 64 | 4 / 256 | Sinusoidal / full | 0 | AdamW / cosine warmup | 3e-4 | 0 | 3.82 ± 0.96 |
| Mess3 | 16 | 2 × 64 | 4 / 256 | Sinusoidal / full | 0 | AdamW / cosine warmup | 1e-4 | 1e-2 | 2.47 ± 0.37 |
| Static Gaussian, mean separation | 4 | 4 × 32 | 2 / 128 | Sinusoidal / full | 0.1 | AdamW / cosine warmup | 3e-4 | 1e-4 | 1.64 ± 0.09 |
| Static Gaussian, dynamics only | 2 | 6 × 64 | 4 / 256 | RoPE / causal | 0.1 | AdamW / cosine warmup | 1e-4 | 1e-4 | 5.73 ± 0.19 |

## Best RNN setup for each process

The RNN is an LSTM. All five configurations use a plateau scheduler.

| Process | `k` | Shape | Direction | Dropout | Optimizer | LR | WD | KL |
|---|---:|---:|---|---:|---|---:|---:|---:|
| CpG | 8 | 4 × 128 | Uni | 0.1 | Adam | 1e-3 | 1e-4 | 2.77 ± 0.12 |
| Anchored Gaussian | 32 | 2 × 64 | Bi | 0 | RMSprop | 1e-3 | 0 | 29.56 ± 4.06 |
| Mess3 | 32 | 2 × 128 | Uni | 0 | AdamW | 1e-3 | 0 | 1.78 ± 0.24 |
| Static Gaussian, mean separation | 32 | 1 × 256 | Uni | 0 | Adam | 3e-3 | 1e-4 | 1.48 ± 0.08 |
| Static Gaussian, dynamics only | 2 | 4 × 64 | Uni | 0 | Adam | 3e-3 | 1e-4 | 2.19 ± 0.14 |

## RNN and Transformer comparison by process

Both finalists use the same horizon in each row. Latency is for 256 prefixes × 32 rollouts on the same GPU per pair, with prefix caching for static LSTMs.

| Process | `k` | LSTM KL | Transformer KL | LSTM / Transformer latency (ms) | Pick |
|---|---:|---:|---:|---:|---|
| CpG | 8 | 2.77 ± 0.12 | 4.25 ± 0.69 | 556 / 298 | LSTM |
| Anchored Gaussian | 16 | 32.08 ± 1.24 | 3.82 ± 0.96 | 1714 / 333 | Transformer |
| Mess3 | 32 | 1.78 ± 0.24 | 4.77 ± 0.79 | 567 / 285 | LSTM |
| Static Gaussian, mean separation | 32 | 1.48 ± 0.08 | 3.08 ± 0.22 | 18 / 299 | LSTM |
| Static Gaussian, dynamics only | 2 | 2.19 ± 0.14 | 5.73 ± 0.19 | 6 / 311 | LSTM |

## Transformer vs. RNN overall

| Across all 25 process–horizon pairs | LSTM | Transformer |
|---|---:|---:|
| Lower KL | 20 | 5 |
| Median KL | **2.80** | 4.39 |
| Equal-weight mean KL | 10.53 | **7.33** |
| Faster rollout benchmark | 11 | 14 |

The LSTM wins on the typical pair. The Transformer’s advantage on anchored Gaussian drives its lower overall mean.

## Shared setups for the next run

- **LSTM** — 4 layers × 128, unidirectional, dropout 0.1, Adam, LR `1e-3`, WD `1e-4`, plateau. This is the tested CpG winner. All five LSTM finalists at the chosen horizons used plateau scheduling, and four were unidirectional.
- **Transformer** — 4 layers × 64, 4 heads, FFN 256, sinusoidal positions, full attention, dropout 0, AdamW, LR `3e-4`, WD `0`, cosine with warmup. This is the tested anchored Gaussian winner. Across the five per-process Transformer winners, four used full attention and all five used cosine with warmup.

Each exact config was tested on its source process only. Run **10 fits**, one of each architecture per setup in [Best data-generating setup for each process](#best-data-generating-setup-for-each-process), with a matching model seed and the same seed-42 episodes. Keep 50,000 training and 5,000 validation episodes, batch size 128, sampled-label cross-entropy with uniform cutoffs from 8 to `t+k`, continuous-input projection plus LayerNorm, gradient clipping at 1.0, and a 100-epoch cap with patience 10 on mean validation KL. [Suite configuration](../../../cfg/selection.yaml)

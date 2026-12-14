# MSE-Router and SentiLLM with Qwen2.5-7B

[Per-seed metrics](per_seed.csv) · [Means and sample standard deviations](summary.csv) · [Full comparison](../paper_external_comparison.md)

These local reproductions use a frozen Qwen2.5-7B backbone. Each row summarizes seeds 1111, 2222 and 3333. We selected each checkpoint by validation MAE and report the corresponding test metrics. The ± values are sample standard deviations across seeds.

| Dataset | Model | Input | Validation MAE | Test MAE | Test correlation | Test Acc2 (%) | Test F1 (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CMU-MOSI | MSE-Router | unaligned | `0.5085 ± 0.0182` | `0.5613 ± 0.0088` | `0.8749 ± 0.0008` | `87.55 ± 0.69` | `87.39 ± 0.75` |
| CMU-MOSI | SentiLLM | unaligned | `0.5562 ± 0.0138` | `0.5852 ± 0.0171` | `0.8747 ± 0.0046` | `89.68 ± 0.72` | `89.69 ± 0.69` |
| CMU-MOSEI | SentiLLM | unaligned | `0.4700 ± 0.0007` | `0.4974 ± 0.0034` | `0.8094 ± 0.0025` | `87.50 ± 0.59` | `87.50 ± 0.60` |
| CH-SIMS | SentiLLM | unaligned | `0.4049 ± 0.0059` | `0.4238 ± 0.0095` | `0.6207 ± 0.0201` | `79.80 ± 0.88` | `79.71 ± 0.86` |
| CH-SIMS v2 | MSE-Router | unaligned | `0.2882 ± 0.0150` | `0.2847 ± 0.0081` | `0.7277 ± 0.0092` | `82.33 ± 0.46` | `82.15 ± 0.58` |
| CH-SIMS v2 | SentiLLM | unaligned | `0.3129 ± 0.0088` | `0.3146 ± 0.0031` | `0.6984 ± 0.0058` | `78.92 ± 1.05` | `79.00 ± 1.03` |
| CMU-MOSI | SentiLLM | aligned | `0.5478 ± 0.0169` | `0.5860 ± 0.0199` | `0.8788 ± 0.0059` | `89.43 ± 1.14` | `89.47 ± 1.13` |

## Reading the results

- MSE-Router has completed records for CMU-MOSI and CH-SIMS v2. Its validation step also chooses between uncalibrated and temperature-calibrated predictions. The per-seed table records the selected stage and the training epoch.
- SentiLLM uses the checkpoint with the lowest validation MAE. The test-selected audit runs are excluded. Aligned and unaligned CMU-MOSI runs remain separate. CH-SIMS used the FP16-safe feature file.
- The binary metrics above exclude neutral labels on MOSI and MOSEI. The CSVs include both Non0 and Has0 for those datasets. CH-SIMS and CH-SIMS v2 use the full binary split. F1 is support-weighted. All accuracy and F1 values are percentages.
- CSV cells are blank when a metric does not apply. Each column with an SD uses the sample denominator of two. Metrics retain the precision of the source records. Training and preprocessing differ across methods, so these comparisons do not isolate a single architectural change.

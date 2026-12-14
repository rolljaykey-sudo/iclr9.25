# Same-Backbone Qwen2.5-7B Baselines: MSE-Router and SentiLLM

[Per-seed records](per_seed.csv) · [Aggregated means and SDs](summary.csv) · [External baseline comparison](../paper_external_comparison.md)

To control for base-model capacity relative to `ChatGLM3-6B` and `Llama-2-7B` baselines, this directory archives local three-seed (`1111`, `2222`, `3333`) reproductions of **SentiLLM** (published LLM-adapter baseline) and **MSE-Router** (an earlier internal routing baseline) built on the same frozen `Qwen2.5-7B` backbone used by `CoMoR-OnePass`. Every run selects its evaluation checkpoint strictly by minimum validation MAE (`mean ± sample SD` across the three seeds, `ddof = 1`).

| Dataset | Method | Alignment | Valid MAE | Test MAE | Test Corr | Test Acc2 (%) | Test F1 (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CMU-MOSI | MSE-Router | unaligned | 0.5085 ± 0.0182 | 0.5613 ± 0.0088 | 0.8749 ± 0.0008 | 87.55 ± 0.69 | 87.39 ± 0.75 |
| CMU-MOSI | SentiLLM | unaligned | 0.5562 ± 0.0138 | 0.5852 ± 0.0171 | 0.8747 ± 0.0046 | 89.68 ± 0.72 | 89.69 ± 0.69 |
| CMU-MOSEI | SentiLLM | unaligned | 0.4700 ± 0.0007 | 0.4974 ± 0.0034 | 0.8094 ± 0.0025 | 87.50 ± 0.59 | 87.50 ± 0.60 |
| CH-SIMS | SentiLLM | unaligned | 0.4049 ± 0.0059 | 0.4238 ± 0.0095 | 0.6207 ± 0.0201 | 79.80 ± 0.88 | 79.71 ± 0.86 |
| CH-SIMS v2 | MSE-Router | unaligned | 0.2882 ± 0.0150 | 0.2847 ± 0.0081 | 0.7277 ± 0.0092 | 82.33 ± 0.46 | 82.15 ± 0.58 |
| CH-SIMS v2 | SentiLLM | unaligned | 0.3129 ± 0.0088 | 0.3146 ± 0.0031 | 0.6984 ± 0.0058 | 78.92 ± 1.05 | 79.00 ± 1.03 |
| CMU-MOSI | SentiLLM | aligned | 0.5478 ± 0.0169 | 0.5860 ± 0.0199 | 0.8788 ± 0.0059 | 89.43 ± 1.14 | 89.47 ± 1.13 |

## Protocol and Metric Conventions

- **Checkpoint and stage selection**: `MSE-Router` runs cover unaligned CMU-MOSI and CH-SIMS v2, where validation MAE also chooses between raw (`stage1`) and temperature-calibrated (`calibrated`) predictions; the selected stage and epoch for each seed are recorded in [`per_seed.csv`](per_seed.csv). `SentiLLM` runs use the epoch minimizing validation MAE (excluding diagnostic test-selected audit runs), keep word-aligned and unaligned CMU-MOSI evaluations separate, and use the FP16-safe pre-extracted feature file on CH-SIMS.
- **Classification metrics and CSV schema**: In the summary table above, `Test Acc2` and `Test F1` report support-weighted `Non0` binary classification (excluding neutral zero labels) on CMU-MOSI and CMU-MOSEI, and full binary classification on CH-SIMS and CH-SIMS v2; [`per_seed.csv`](per_seed.csv) and [`summary.csv`](summary.csv) additionally include `Has0` columns for MOSI/MOSEI alongside `Acc3`, `Acc5`, and `Acc7` where defined (inapplicable dataset-metric cells are left blank).
- **Comparability scope**: Standard deviations use sample denominator `n - 1 = 2`, and CSV entries preserve full source precision. Although sharing the `Qwen2.5-7B` backbone removes base-LLM scaling differences, training objectives, sequence formatting, and feature preprocessing follow each baseline's own pipeline rather than a single-variable ablation.

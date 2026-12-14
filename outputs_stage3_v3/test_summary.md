# CoMoR-OnePass Held-Out Test Summary Across Four Datasets

All models below are evaluated on the unaligned held-out test splits using validation-selected checkpoints and 5-fold source-video-grouped out-of-fold readout fits across deployment seeds `1111`, `2222`, and `3333`. Confidence intervals use 5,000 paired bootstrap draws over source videos.

Internal baseline labels refer to earlier project milestones: `Stage 2 Dual-7B` uses two separate 7B models (text and multimodal) with a lightweight auxiliary probe; `Stage 3_mid` injects audio-visual tokens at blocks 14..17 of a single 7B decoder; and `Combo 1` / `Combo 2` represent intermediate two-coalition single-pass prototypes.

## Test MAE Overview (Native Scale ↓)

| Dataset | Dual-7B (`2×7B`) | Stage 3_mid Pure-7B (`S_static`) | Stage 3_mid + Probe (`R_anchor`) | Combo 1 (`U4_R_CU`) | Combo 2 (`U4_R_CU`) | CoMoR-OnePass (`R_CU`) |
|---|---:|---:|---:|---:|---:|---:|
| CMU-MOSI (n=686) | 0.53545 | 0.54019 | 0.54172 | 0.54170 | 0.54624 | **0.53021** |
| CMU-MOSEI (n=4659) | 0.46648 | 0.48188 | 0.47772 | 0.47570 | 0.46075 | **0.46000** |
| CH-SIMS (n=457) | 0.33149 | 0.32451 | 0.31919 | 0.31635 | 0.31790 | **0.32062** |
| CH-SIMS v2 (n=1034) | 0.26177 | 0.24847 | 0.24515 | 0.24688 | 0.25477 | **0.24152** |

## CMU-MOSI Test Split (n=686)

Median RTX 3090 latency relative to Stage 2 Dual-7B: Stage 3_mid B1 `0.6371x` · Combo 2 B1 `0.6405x` · CoMoR-OnePass B1 `0.7295x` (B4 `0.8307x`).

| Method / Readout | MAE ± SD ↓ | Corr ↑ | Non0 Acc2 (%) ↑ | Non0 F1 (%) ↑ | Has0 Acc2 (%) ↑ | Has0 F1 (%) ↑ | Acc7 (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 2 Dual-7B (`U_four`) | 0.53545 ± 0.0080 | 0.8923 | 90.19 | 90.18 | 88.10 | 88.04 | 50.68 |
| Stage 3_mid Pure-7B (`S_static`) | 0.54019 ± 0.0056 | 0.8892 | 89.28 | 89.29 | 87.03 | 86.99 | 50.68 |
| Stage 3_mid + Probe (`R_anchor`) | 0.54172 ± 0.0058 | 0.8892 | 89.38 | 89.39 | 87.22 | 87.19 | 50.87 |
| Combo 1 (`U4_R_CU`) | 0.54170 ± 0.0072 | 0.8892 | 89.48 | 89.50 | 87.22 | 87.19 | 50.83 |
| Combo 2 Pure-7B (`S_R_CU`) | 0.54575 ± 0.0052 | 0.8864 | 89.33 | 89.34 | 87.12 | 87.09 | 50.73 |
| Combo 2 + Probe (`U4_R_CU`) | 0.54624 ± 0.0068 | 0.8870 | 89.23 | 89.24 | 87.03 | 86.99 | 50.68 |
| CoMoR-OnePass `T` | 0.53580 ± 0.0100 | 0.8897 | 89.58 | 89.59 | 87.56 | 87.53 | 51.55 |
| CoMoR-OnePass `TA` | 0.54024 ± 0.0048 | 0.8884 | 89.58 | 89.60 | 87.66 | 87.64 | 51.27 |
| CoMoR-OnePass `TV` | 0.55619 ± 0.0078 | 0.8843 | 89.13 | 89.15 | 87.17 | 87.16 | 49.85 |
| CoMoR-OnePass `TAV` | 0.57423 ± 0.0034 | 0.8797 | 89.68 | 89.70 | 87.71 | 87.69 | 51.75 |
| CoMoR-OnePass `Static_Simplex` | 0.53021 ± 0.0050 | 0.8939 | 89.63 | 89.65 | 87.71 | 87.68 | 52.19 |
| CoMoR-OnePass `R_C` | 0.53021 ± 0.0050 | 0.8939 | 89.63 | 89.65 | 87.71 | 87.68 | 52.19 |
| CoMoR-OnePass `R_U` | 0.53021 ± 0.0050 | 0.8939 | 89.63 | 89.65 | 87.71 | 87.68 | 52.19 |
| **CoMoR-OnePass `R_CU`** | 0.53021 ± 0.0050 | 0.8939 | 89.63 | 89.65 | 87.71 | 87.68 | 52.19 |
| CoMoR-OnePass `Oracle_2_hard` | 0.42065 ± 0.0032 | 0.9250 | 92.43 | 92.43 | 90.43 | 90.41 | 61.95 |
| CoMoR-OnePass `Oracle_4_hard` | 0.36932 ± 0.0035 | 0.9351 | 93.45 | 93.45 | 91.35 | 91.34 | 66.62 |

| Paired Contrast on Test Split (Native MAE) | Gain [95% Video Bootstrap CI] | Positive Seeds |
|---|---:|---:|
| CoMoR-OnePass (`R_CU`) over Mid14_R_anchor | +0.01151 [-0.00159, +0.02398] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Mid14_S_static | +0.00998 [-0.00267, +0.02219] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Dual7B_U_four | +0.00523 [-0.01176, +0.02173] | 2/3 |
| CoMoR-OnePass (`R_CU`) over Combo1_U4_R_CU | +0.01149 [-0.00129, +0.02356] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Combo2_U4_R_CU | +0.01603 [+0.00383, +0.02801] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Combo2_Pure7B_S_R_CU | +0.01554 [+0.00321, +0.02733] | 3/3 |

## CMU-MOSEI Test Split (n=4659)

Median RTX 3090 latency relative to Stage 2 Dual-7B: Stage 3_mid B1 `0.6799x` · Combo 2 B1 `0.6593x` · CoMoR-OnePass B1 `0.7307x` (B4 `0.7395x`).

| Method / Readout | MAE ± SD ↓ | Corr ↑ | Non0 Acc2 (%) ↑ | Non0 F1 (%) ↑ | Has0 Acc2 (%) ↑ | Has0 F1 (%) ↑ | Acc7 (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 2 Dual-7B (`U_four`) | 0.46648 ± 0.0010 | 0.8358 | 88.76 | 88.69 | 85.40 | 85.68 | 58.28 |
| Stage 3_mid Pure-7B (`S_static`) | 0.48188 ± 0.0109 | 0.8329 | 88.89 | 88.87 | 85.30 | 85.65 | 56.29 |
| Stage 3_mid + Probe (`R_anchor`) | 0.47772 ± 0.0077 | 0.8345 | 88.73 | 88.72 | 84.38 | 84.79 | 56.72 |
| Combo 1 (`U4_R_CU`) | 0.47570 ± 0.0072 | 0.8346 | 88.74 | 88.73 | 84.72 | 85.12 | 56.76 |
| Combo 2 Pure-7B (`S_R_CU`) | 0.46201 ± 0.0008 | 0.8367 | 89.16 | 89.12 | 85.65 | 85.96 | 58.35 |
| Combo 2 + Probe (`U4_R_CU`) | 0.46075 ± 0.0008 | 0.8376 | 89.09 | 89.05 | 85.07 | 85.42 | 58.20 |
| CoMoR-OnePass `T` | 0.47044 ± 0.0007 | 0.8283 | 88.98 | 88.93 | 86.09 | 86.35 | 56.89 |
| CoMoR-OnePass `TA` | 0.46959 ± 0.0014 | 0.8296 | 88.68 | 88.64 | 85.66 | 85.94 | 56.85 |
| CoMoR-OnePass `TV` | 0.46473 ± 0.0008 | 0.8339 | 88.87 | 88.83 | 85.56 | 85.87 | 57.62 |
| CoMoR-OnePass `TAV` | 0.47580 ± 0.0027 | 0.8235 | 88.79 | 88.75 | 85.10 | 85.42 | 56.99 |
| CoMoR-OnePass `Static_Simplex` | 0.46000 ± 0.0004 | 0.8377 | 89.16 | 89.12 | 85.66 | 85.97 | 57.84 |
| CoMoR-OnePass `R_C` | 0.46000 ± 0.0004 | 0.8377 | 89.16 | 89.12 | 85.66 | 85.97 | 57.84 |
| CoMoR-OnePass `R_U` | 0.46000 ± 0.0004 | 0.8377 | 89.16 | 89.12 | 85.66 | 85.97 | 57.84 |
| **CoMoR-OnePass `R_CU`** | 0.46000 ± 0.0004 | 0.8377 | 89.16 | 89.12 | 85.66 | 85.97 | 57.84 |
| CoMoR-OnePass `Oracle_2_hard` | 0.37971 ± 0.0014 | 0.8780 | 91.65 | 91.62 | 87.74 | 87.99 | 65.71 |
| CoMoR-OnePass `Oracle_4_hard` | 0.34773 ± 0.0013 | 0.8913 | 92.41 | 92.39 | 88.32 | 88.56 | 68.83 |

| Paired Contrast on Test Split (Native MAE) | Gain [95% Video Bootstrap CI] | Positive Seeds |
|---|---:|---:|
| CoMoR-OnePass (`R_CU`) over Mid14_R_anchor | +0.01772 [+0.01375, +0.02178] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Mid14_S_static | +0.02189 [+0.01782, +0.02598] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Dual7B_U_four | +0.00648 [+0.00195, +0.01108] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Combo1_U4_R_CU | +0.01570 [+0.01182, +0.01955] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Combo2_U4_R_CU | +0.00075 [-0.00257, +0.00408] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Combo2_Pure7B_S_R_CU | +0.00201 [-0.00140, +0.00540] | 3/3 |

## CH-SIMS Test Split (n=457)

Median RTX 3090 latency relative to Stage 2 Dual-7B: Stage 3_mid B1 `0.6468x` · Combo 2 B1 `0.6517x` · CoMoR-OnePass B1 `0.7252x` (B4 `0.7980x`).

| Method / Readout | MAE ± SD ↓ | Corr ↑ | Acc2 (%) ↑ | F1 (%) ↑ | Acc3 (%) ↑ | Acc5 (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Stage 2 Dual-7B (`U_four`) | 0.33149 ± 0.0100 | 0.7440 | 82.79 | 83.13 | 70.24 | 48.80 |
| Stage 3_mid Pure-7B (`S_static`) | 0.32451 ± 0.0040 | 0.7567 | 84.17 | 84.44 | 74.91 | 52.52 |
| Stage 3_mid + Probe (`R_anchor`) | 0.31919 ± 0.0018 | 0.7674 | 83.81 | 84.15 | 73.81 | 50.69 |
| Combo 1 (`U4_R_CU`) | 0.31635 ± 0.0033 | 0.7621 | 84.32 | 84.57 | 73.45 | 51.28 |
| Combo 2 Pure-7B (`S_R_CU`) | 0.33417 ± 0.0061 | 0.7394 | 83.37 | 83.64 | 73.09 | 50.84 |
| Combo 2 + Probe (`U4_R_CU`) | 0.31790 ± 0.0047 | 0.7671 | 84.97 | 85.22 | 72.28 | 49.02 |
| CoMoR-OnePass `T` | 0.35882 ± 0.0022 | 0.6964 | 80.89 | 81.28 | 69.44 | 46.02 |
| CoMoR-OnePass `TA` | 0.36307 ± 0.0058 | 0.6839 | 80.23 | 80.65 | 68.93 | 47.99 |
| CoMoR-OnePass `TV` | 0.33345 ± 0.0114 | 0.7306 | 84.25 | 84.53 | 71.55 | 52.44 |
| CoMoR-OnePass `TAV` | 0.33591 ± 0.0021 | 0.7261 | 83.44 | 83.71 | 71.70 | 52.74 |
| CoMoR-OnePass `Static_Simplex` | 0.32062 ± 0.0040 | 0.7653 | 84.83 | 85.06 | 73.89 | 53.76 |
| CoMoR-OnePass `R_C` | 0.32062 ± 0.0040 | 0.7653 | 84.83 | 85.06 | 73.89 | 53.76 |
| CoMoR-OnePass `R_U` | 0.32062 ± 0.0040 | 0.7653 | 84.83 | 85.06 | 73.89 | 53.76 |
| **CoMoR-OnePass `R_CU`** | 0.32062 ± 0.0040 | 0.7653 | 84.83 | 85.06 | 73.89 | 53.76 |
| CoMoR-OnePass `Oracle_2_hard` | 0.23884 ± 0.0020 | 0.8529 | 87.96 | 88.19 | 79.43 | 63.31 |
| CoMoR-OnePass `Oracle_4_hard` | 0.18938 ± 0.0038 | 0.8960 | 90.30 | 90.49 | 83.30 | 70.97 |

| Paired Contrast on Test Split (Native MAE) | Gain [95% Video Bootstrap CI] | Positive Seeds |
|---|---:|---:|
| CoMoR-OnePass (`R_CU`) over Mid14_R_anchor | -0.00143 [-0.01791, +0.01364] | 1/3 |
| CoMoR-OnePass (`R_CU`) over Mid14_S_static | +0.00389 [-0.01093, +0.01793] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Dual7B_U_four | +0.01088 [-0.00343, +0.02435] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Combo1_U4_R_CU | -0.00427 [-0.02130, +0.01190] | 0/3 |
| CoMoR-OnePass (`R_CU`) over Combo2_U4_R_CU | -0.00272 [-0.01976, +0.01251] | 1/3 |
| CoMoR-OnePass (`R_CU`) over Combo2_Pure7B_S_R_CU | +0.01355 [-0.00191, +0.02714] | 3/3 |

## CH-SIMS v2 Test Split (n=1034)

Median RTX 3090 latency relative to Stage 2 Dual-7B: Stage 3_mid B1 `0.6487x` · Combo 2 B1 `0.6545x` · CoMoR-OnePass B1 `0.7122x` (B4 `0.7598x`).

| Method / Readout | MAE ± SD ↓ | Corr ↑ | Acc2 (%) ↑ | F1 (%) ↑ | Acc3 (%) ↑ | Acc5 (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Stage 2 Dual-7B (`U_four`) | 0.26177 ± 0.0028 | 0.7859 | 83.14 | 83.22 | 77.21 | 58.03 |
| Stage 3_mid Pure-7B (`S_static`) | 0.24847 ± 0.0033 | 0.7870 | 83.66 | 83.74 | 78.47 | 62.57 |
| Stage 3_mid + Probe (`R_anchor`) | 0.24515 ± 0.0031 | 0.7971 | 83.95 | 84.02 | 78.47 | 62.31 |
| Combo 1 (`U4_R_CU`) | 0.24688 ± 0.0035 | 0.7934 | 84.36 | 84.43 | 78.66 | 62.38 |
| Combo 2 Pure-7B (`S_R_CU`) | 0.25757 ± 0.0016 | 0.7769 | 83.53 | 83.60 | 77.34 | 60.15 |
| Combo 2 + Probe (`U4_R_CU`) | 0.25477 ± 0.0014 | 0.7860 | 83.91 | 83.98 | 77.30 | 59.61 |
| CoMoR-OnePass `T` | 0.29617 ± 0.0013 | 0.7197 | 80.98 | 81.06 | 75.47 | 54.77 |
| CoMoR-OnePass `TA` | 0.28207 ± 0.0017 | 0.7229 | 80.24 | 80.33 | 75.05 | 58.64 |
| CoMoR-OnePass `TV` | 0.25462 ± 0.0068 | 0.7740 | 83.95 | 84.03 | 78.69 | 60.19 |
| CoMoR-OnePass `TAV` | 0.24919 ± 0.0058 | 0.7761 | 84.75 | 84.83 | 78.11 | 62.12 |
| CoMoR-OnePass `Static_Simplex` | 0.24152 ± 0.0050 | 0.7941 | 84.72 | 84.80 | 78.72 | 62.99 |
| CoMoR-OnePass `R_C` | 0.24152 ± 0.0050 | 0.7941 | 84.72 | 84.80 | 78.72 | 62.99 |
| CoMoR-OnePass `R_U` | 0.24152 ± 0.0050 | 0.7941 | 84.72 | 84.80 | 78.72 | 62.99 |
| **CoMoR-OnePass `R_CU`** | 0.24152 ± 0.0050 | 0.7941 | 84.72 | 84.80 | 78.72 | 62.99 |
| CoMoR-OnePass `Oracle_2_hard` | 0.18543 ± 0.0039 | 0.8633 | 88.56 | 88.61 | 83.91 | 70.99 |
| CoMoR-OnePass `Oracle_4_hard` | 0.15142 ± 0.0041 | 0.8916 | 89.17 | 89.22 | 86.20 | 76.21 |

| Paired Contrast on Test Split (Native MAE) | Gain [95% Video Bootstrap CI] | Positive Seeds |
|---|---:|---:|
| CoMoR-OnePass (`R_CU`) over Mid14_R_anchor | +0.00364 [-0.00392, +0.01106] | 2/3 |
| CoMoR-OnePass (`R_CU`) over Mid14_S_static | +0.00696 [-0.00075, +0.01448] | 2/3 |
| CoMoR-OnePass (`R_CU`) over Dual7B_U_four | +0.02025 [+0.00992, +0.03071] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Combo1_U4_R_CU | +0.00536 [-0.00313, +0.01396] | 2/3 |
| CoMoR-OnePass (`R_CU`) over Combo2_U4_R_CU | +0.01325 [+0.00350, +0.02362] | 3/3 |
| CoMoR-OnePass (`R_CU`) over Combo2_Pure7B_S_R_CU | +0.01605 [+0.00563, +0.02718] | 3/3 |


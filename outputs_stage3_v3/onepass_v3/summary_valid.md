# CoMoR-OnePass v3 official validation

| Dataset | Method | Native MAE, three-seed mean |
| --- | --- | ---: |
| mosi | Oracle_2_hard | 0.40607 |
| mosi | Oracle_2_segment | 0.38685 |
| mosi | Oracle_4_hard | 0.35676 |
| mosi | Oracle_4_segment | 0.34182 |
| mosi | R_C | 0.50594 |
| mosi | R_CU | 0.50594 |
| mosi | R_CU_mean | 0.50587 |
| mosi | R_CU_shuffle | 0.50594 |
| mosi | R_U | 0.50594 |
| mosi | Static_Simplex | 0.50594 |
| mosi | T | 0.51630 |
| mosi | TA | 0.51652 |
| mosi | TAV | 0.54167 |
| mosi | TV | 0.52093 |
| mosei | Oracle_2_hard | 0.36203 |
| mosei | Oracle_2_segment | 0.35056 |
| mosei | Oracle_4_hard | 0.33150 |
| mosei | Oracle_4_segment | 0.32274 |
| mosei | R_C | 0.43668 |
| mosei | R_CU | 0.43668 |
| mosei | R_CU_mean | 0.43660 |
| mosei | R_CU_shuffle | 0.43668 |
| mosei | R_U | 0.43668 |
| mosei | Static_Simplex | 0.43668 |
| mosei | T | 0.44826 |
| mosei | TA | 0.44482 |
| mosei | TAV | 0.45451 |
| mosei | TV | 0.44040 |
| sims | Oracle_2_hard | 0.25870 |
| sims | Oracle_2_segment | 0.24145 |
| sims | Oracle_4_hard | 0.21149 |
| sims | Oracle_4_segment | 0.19600 |
| sims | R_C | 0.35207 |
| sims | R_CU | 0.35207 |
| sims | R_CU_mean | 0.35197 |
| sims | R_CU_shuffle | 0.35207 |
| sims | R_U | 0.35207 |
| sims | Static_Simplex | 0.35207 |
| sims | T | 0.38550 |
| sims | TA | 0.40118 |
| sims | TAV | 0.36489 |
| sims | TV | 0.36840 |
| simsv2 | Oracle_2_hard | 0.19748 |
| simsv2 | Oracle_2_segment | 0.18382 |
| simsv2 | Oracle_4_hard | 0.16423 |
| simsv2 | Oracle_4_segment | 0.15390 |
| simsv2 | R_C | 0.26555 |
| simsv2 | R_CU | 0.26555 |
| simsv2 | R_CU_mean | 0.26558 |
| simsv2 | R_CU_shuffle | 0.26555 |
| simsv2 | R_U | 0.26555 |
| simsv2 | Static_Simplex | 0.26555 |
| simsv2 | T | 0.30491 |
| simsv2 | TA | 0.29353 |
| simsv2 | TAV | 0.26965 |
| simsv2 | TV | 0.27916 |

R_CU native MAE improvement over the supplied validation averages.

| Dataset | Stage 3_mid | Dual-7B | Combo 2 |
| --- | ---: | ---: | ---: |
| mosi | +0.00866 | -0.00734 | +0.01136 |
| mosei | +0.02317 | +0.00942 | +0.00603 |
| sims | -0.01797 | -0.00747 | -0.02067 |
| simsv2 | -0.00215 | +0.00925 | +0.00485 |

Paired 5,000-draw source-video bootstrap contrasts (native MAE).

| Dataset | Contrast | Mean [95% CI] | Positive seeds |
| --- | --- | ---: | ---: |
| mosi | R_CU over Static_Simplex | +0.00000 [+0.00000, +0.00000] | 0/3 |
| mosi | R_CU over R_C | +0.00000 [+0.00000, +0.00000] | 0/3 |
| mosi | R_CU over R_U | +0.00000 [+0.00000, +0.00000] | 0/3 |
| mosi | R_CU over R_CU_shuffle | +0.00000 [-0.00000, +0.00000] | 2/3 |
| mosi | Oracle_4_hard over Oracle_2_hard | +0.04931 [+0.04379, +0.05485] | 3/3 |
| mosei | R_CU over Static_Simplex | +0.00000 [+0.00000, +0.00000] | 0/3 |
| mosei | R_CU over R_C | +0.00000 [+0.00000, +0.00000] | 0/3 |
| mosei | R_CU over R_U | +0.00000 [+0.00000, +0.00000] | 0/3 |
| mosei | R_CU over R_CU_shuffle | +0.00000 [-0.00000, +0.00000] | 2/3 |
| mosei | Oracle_4_hard over Oracle_2_hard | +0.03054 [+0.02856, +0.03264] | 3/3 |
| sims | R_CU over Static_Simplex | +0.00000 [+0.00000, +0.00000] | 0/3 |
| sims | R_CU over R_C | +0.00000 [+0.00000, +0.00000] | 0/3 |
| sims | R_CU over R_U | +0.00000 [+0.00000, +0.00000] | 0/3 |
| sims | R_CU over R_CU_shuffle | -0.00000 [-0.00000, +0.00000] | 1/3 |
| sims | Oracle_4_hard over Oracle_2_hard | +0.04721 [+0.04105, +0.05382] | 3/3 |
| simsv2 | R_CU over Static_Simplex | +0.00000 [+0.00000, +0.00000] | 0/3 |
| simsv2 | R_CU over R_C | +0.00000 [+0.00000, +0.00000] | 0/3 |
| simsv2 | R_CU over R_U | +0.00000 [+0.00000, +0.00000] | 0/3 |
| simsv2 | R_CU over R_CU_shuffle | -0.00000 [-0.00000, +0.00000] | 1/3 |
| simsv2 | Oracle_4_hard over Oracle_2_hard | +0.03326 [+0.02881, +0.03788] | 3/3 |

Median end-to-end latency relative to live Stage 2 Dual-7B on RTX 3090.

| Dataset | B1 | B4 | Both ≤ 0.72 |
| --- | ---: | ---: | --- |
| mosi | 0.7295 | 0.8307 | miss |
| mosei | 0.7307 | 0.7395 | miss |
| sims | 0.7252 | 0.7980 | miss |
| simsv2 | 0.7122 | 0.7598 | miss |

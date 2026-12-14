# CoMoR-OnePass Architecture Ablation Report (CMU-MOSI and CH-SIMS)

This report documents the complete results of 160 training runs and 20 held-out control evaluations comparing `CoMoR-OnePass` against ten structural and optimization baselines on **CMU-MOSI** and **CH-SIMS**. For each control-dataset cell, five source-video-grouped cross-validation folds and three deployment seeds (`1111`, `2222`, `3333`) were trained under the same fold assignments, random seeds, and two-stage epoch horizons as `CoMoR-OnePass`. Out-of-fold calibration and static simplex weights were fitted independently for every control using training-split predictions only, and test metrics are averaged across the three deployment seeds.

See [findings.md](findings.md) for an executive synthesis and [evidence.md](evidence.md) for modality-swap interventions, inter-branch error correlations, and pairwise contrasts among controls.

## Control Configurations

Across the tables below, `T`, `TA`, `TV`, and `TAV` denote the text-only, text-audio, text-video, and full text-audio-video coalition branches, and `K/V` refers to the attention key and value states of the clean text prefix.

| Control | Architectural / Training Variant |
| --- | --- |
| B1 | Single full-input (`TAV`) prediction head |
| B2 | Four prediction heads sharing one full-input (`TAV`) hidden state |
| B3 | Four independent full-input (`TAV`) queries with role-split upper-layer LoRA |
| B4 | Dedicated clean text head (`T`) plus three full-input (`TAV`) queries |
| C1 | Standard lower-triangular causal attention mask with consecutive RoPE positions |
| C2 | CoMoR-OnePass clean-text edges and RoPE positions preserved; causal attention opened across the multimodal suffix |
| C3 | Cross-modal visibility opened solely for `TA` and `TV` queries across both audio and visual banks |
| D1 | Text `K/V` gradients enabled under continuous joint training (no stage-two text freeze) |
| D2 | Text `K/V` gradients blocked under continuous joint training (no stage-two text freeze) |
| D3 | Text `K/V` gradients enabled during stage one, with stage-two text freezing retained |

## Retrained Controls and Static Fusion

In the table below, `Delta` is defined as `Control Test MAE - CoMoR-OnePass Test MAE`, so positive values indicate lower error for `CoMoR-OnePass`. Confidence intervals are 95% paired percentile intervals over 5,000 resamples of test source videos. Controls on the same dataset share the same locked `CoMoR-OnePass` reference predictions.

| Control | Dataset | Valid MAE | Test MAE | CoMoR-OnePass Test MAE | Delta | 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | MOSI | 0.52202 | 0.55696 | 0.53021 | 0.02675 | [+0.00658, +0.04851] |
| B1 | CH-SIMS | 0.35295 | 0.34894 | 0.32062 | 0.02832 | [+0.00844, +0.04567] |
| B2 | MOSI | 0.54141 | 0.56993 | 0.53021 | 0.03971 | [+0.01762, +0.06275] |
| B2 | CH-SIMS | 0.35142 | 0.33666 | 0.32062 | 0.01604 | [-0.00245, +0.03193] |
| B3 | MOSI | 0.55799 | 0.56938 | 0.53021 | 0.03916 | [+0.02037, +0.05929] |
| B3 | CH-SIMS | 0.34820 | 0.33871 | 0.32062 | 0.01809 | [+0.00209, +0.03333] |
| B4 | MOSI | 0.50666 | 0.53088 | 0.53021 | 0.00066 | [-0.00480, +0.00578] |
| B4 | CH-SIMS | 0.35580 | 0.33706 | 0.32062 | 0.01644 | [+0.00347, +0.02927] |
| C1 | MOSI | 0.51013 | 0.53215 | 0.53021 | 0.00194 | [-0.00529, +0.00892] |
| C1 | CH-SIMS | 0.37284 | 0.32310 | 0.32062 | 0.00248 | [-0.01300, +0.01799] |
| C2 | MOSI | 0.51393 | 0.53263 | 0.53021 | 0.00242 | [-0.00389, +0.00868] |
| C2 | CH-SIMS | 0.35751 | 0.31539 | 0.32062 | -0.00523 | [-0.01250, +0.00223] |
| C3 | MOSI | 0.50774 | 0.53211 | 0.53021 | 0.00189 | [-0.00266, +0.00645] |
| C3 | CH-SIMS | 0.35777 | 0.32288 | 0.32062 | 0.00226 | [-0.00567, +0.00964] |
| D1 | MOSI | 0.50587 | 0.52907 | 0.53021 | -0.00115 | [-0.00517, +0.00263] |
| D1 | CH-SIMS | 0.34702 | 0.31636 | 0.32062 | -0.00426 | [-0.01205, +0.00352] |
| D2 | MOSI | 0.50717 | 0.53260 | 0.53021 | 0.00239 | [-0.00148, +0.00646] |
| D2 | CH-SIMS | 0.35350 | 0.32154 | 0.32062 | 0.00092 | [-0.00325, +0.00528] |
| D3 | MOSI | 0.51175 | 0.52829 | 0.53021 | -0.00192 | [-0.00590, +0.00226] |
| D3 | CH-SIMS | 0.35568 | 0.32178 | 0.32062 | 0.00116 | [-0.00769, +0.00912] |

[Per-branch, equal-weight, and per-seed results](comparisons.csv) · [Polarity error-correction breakdown by control](arm_correction.csv)

## Text-Branch LoRA Gradient Alignment

During deployment runs, we recorded text-LoRA parameter gradients on 16 fixed training clips (partitioned into 4 micro-batches) immediately prior to the optimizer step at epoch 1, at the stage-one text-freeze boundary, and at the final trainable epoch whenever text remained unfrozen. Gradient vectors were computed separately for the text loss and the multimodal endpoint + polarity supervision (excluding `SoftMin`); cosine similarity is undefined when the multimodal gradient norm on text LoRA parameters is identically zero. Per-epoch text validation trajectories were logged solely as diagnostics and were never used for checkpoint selection.

| Control | Dataset | Observed batches | Zero multimodal-gradient batches | Negative / defined cosines | Mean cosine |
| --- | --- | --- | --- | --- | --- |
| D1 | MOSI | 36 | 0 | 6/36 | +0.458 |
| D1 | CH-SIMS | 36 | 0 | 11/36 | +0.325 |
| D2 | MOSI | 36 | 36 | Undefined | Undefined |
| D2 | CH-SIMS | 36 | 36 | Undefined | Undefined |
| D3 | MOSI | 24 | 0 | 8/24 | +0.378 |
| D3 | CH-SIMS | 24 | 0 | 11/24 | +0.258 |

Because the same four diagnostic batches are revisited across epochs and seeds, negative cosine counts indicate episodes of opposing update directions between text and multimodal losses during training, though these gradient snapshots alone do not determine test-set error.

[Batch-level gradient logs](gradients.csv) · [Epoch-by-epoch text validation MAE](text_curves.csv) · [Cross-video modality swaps and branch shifts](perturbations.csv)

## Fixed-Checkpoint Output Subsets (15 Combinations)

Holding the trained `CoMoR-OnePass` checkpoints, temperature parameters, and branch score calibrations fixed, we refitted static convex weights on training out-of-fold predictions for all 15 non-empty subsets of `{T, TA, TV, TAV}`, collapsing duplicate fallback branches whenever a clip lacked audio or video sensors. Values show full test-set MAE (lower is better). Note that this experiment evaluates post-training readout selection rather than retraining with fewer branches.

| Retained branches | MOSI | CH-SIMS |
| --- | --- | --- |
| T | 0.53580 | 0.35882 |
| TA | 0.54024 | 0.36307 |
| TV | 0.55619 | 0.33345 |
| TAV | 0.57423 | 0.33591 |
| T+TA | 0.53453 | 0.35473 |
| T+TV | 0.53652 | 0.33323 |
| T+TAV | 0.52740 | 0.32785 |
| TA+TV | 0.54259 | 0.33122 |
| TA+TAV | 0.53006 | 0.32865 |
| TV+TAV | 0.54439 | 0.31995 |
| T+TA+TV | 0.53660 | 0.33251 |
| T+TA+TAV | 0.52740 | 0.32781 |
| T+TV+TAV | 0.53021 | 0.32062 |
| TA+TV+TAV | 0.53330 | 0.31962 |
| T+TA+TV+TAV | 0.53021 | 0.32062 |

[All splits and paired bootstrap intervals](selected_subsets.csv) · [Fitted OOF simplex weights](baseline/)

## Sentiment Polarity Error Correction

Following standard benchmark conventions, binary polarity on CMU-MOSI excludes neutral (`label == 0`) clips (`Non0`), whereas CH-SIMS includes all test clips with positive scores mapped to the positive class. The correction rate uses the number of `T`-head polarity errors as its denominator; the damage rate uses the number of correct `T`-head predictions; and net gain is expressed in percentage points (`pp`) across all evaluated clips in the stratum. The `Opposed` stratum on CH-SIMS comprises clips where the human unimodal text annotation and at least one unimodal audio or video annotation have strictly opposite signs (excluding zeros in that pair).

| Dataset | Stratum | Clips | Correction rate | Damage rate | Net gain (pp) | 95% CI (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| MOSI | All | 656 | 7.33% | 0.79% | +0.05 | [-0.76, +0.81] |
| CH-SIMS | All | 457 | 40.05% | 4.60% | +3.94 | [+1.25, +6.40] |
| CH-SIMS | Opposed | 83 | 19.95% | 10.02% | -0.40 | [-4.12, +3.07] |

[Per-seed correction and damage counts](selected_correction.csv)

## Inference Efficiency

Latency benchmarks were run on a single RTX 3090 using deployment seed `1111` with pre-loaded GPU tensors, covering temporal modality encoders and all active readout heads while excluding tokenization, host-to-device transfer, and final scalar mixing. On each dataset, complete-modality validation clips were sorted by token length and sampled near the 25th, 50th, and 75th percentiles. Each execution strategy ran 3 warm-up passes followed by 10 randomly interleaved timed iterations; table entries report medians across the 6 dataset-quantile batches (peak memory and max score deviation report maxima). `Speedup vs. OnePass` is the median per-batch ratio `Method Latency / OnePass Latency`, so values above `1.000` indicate that `OnePass` is faster. FLOPs count executed dense GEMMs and convolutions (`2` FLOPs per multiply-add).

| Batch | Execution path | Latency (ms) | Clips/s | Speedup vs. OnePass | Peak memory (MiB) | TFLOPs | Max score delta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | OnePass | 117.759 | 8.492 | 1.000 | 13660.917 | 0.883 | 0.000 |
| 1 | SingleTAV | 89.843 | 11.131 | 0.763 | 13655.736 | 0.294 | 0.006 |
| 1 | Sequential | 363.203 | 2.753 | 3.090 | 13661.823 | 2.085 | 0.043 |
| 1 | Batch4 | 137.441 | 7.276 | 1.167 | 13690.222 | 2.510 | 0.021 |
| 1 | SharedKV | 327.042 | 3.058 | 2.781 | 13663.945 | 1.013 | 0.038 |
| 4 | OnePass | 126.118 | 31.716 | 1.000 | 13695.023 | 3.533 | 0.000 |
| 4 | SingleTAV | 91.522 | 43.705 | 0.726 | 13672.953 | 1.176 | 0.025 |
| 4 | Sequential | 367.746 | 10.877 | 2.915 | 13693.559 | 8.341 | 0.041 |
| 4 | Batch4 | 201.943 | 19.808 | 1.622 | 13793.768 | 10.041 | 0.025 |
| 4 | SharedKV | 330.047 | 12.119 | 2.615 | 13696.710 | 4.052 | 0.025 |
| 8 | OnePass | 167.951 | 47.634 | 1.000 | 13744.129 | 7.170 | 0.000 |
| 8 | SingleTAV | 91.532 | 87.401 | 0.543 | 13704.116 | 2.404 | 0.016 |
| 8 | Sequential | 393.557 | 20.394 | 2.411 | 13730.132 | 16.891 | 0.077 |
| 8 | Batch4 | 376.051 | 21.277 | 2.264 | 13943.320 | 20.292 | 0.030 |
| 8 | SharedKV | 331.790 | 24.112 | 1.968 | 13743.019 | 8.209 | 0.077 |

[Per-dataset timing breakdown](selected_efficiency.csv) · [Raw repeated benchmark observations](efficiency/)

### Numerical Consistency Across Execution Paths

Using identical seed-`1111` weights at batch size `8` across all complete-modality validation clips, we compared unpacked or alternative execution schedules against `OnePass` (`SingleTAV` is compared against the `OnePass` `TAV` head; `Sequential`, `Batch4`, and `SharedKV` are compared against four-branch fused `OnePass`). Small deviations arise from bf16 reduction order across differing tensor shapes, all reported in native dataset units.

| Dataset | Execution path | Clips | MAE delta | Mean abs. score shift | Max abs. score shift | Polarity flip rate |
| --- | --- | --- | --- | --- | --- | --- |
| MOSI | SingleTAV | 229 | -0.002724 | 0.01076 | 0.08497 | 0.46% |
| MOSI | Sequential | 229 | -0.001164 | 0.00799 | 0.06698 | 0.00% |
| MOSI | Batch4 | 229 | -0.001191 | 0.00855 | 0.06029 | 0.00% |
| MOSI | SharedKV | 229 | -0.000786 | 0.00861 | 0.05403 | 0.00% |
| CH-SIMS | SingleTAV | 456 | -0.000102 | 0.00486 | 0.09304 | 0.44% |
| CH-SIMS | Sequential | 456 | +0.000232 | 0.00454 | 0.03957 | 0.00% |
| CH-SIMS | Batch4 | 456 | +0.000577 | 0.00419 | 0.03879 | 0.00% |
| CH-SIMS | SharedKV | 456 | +0.000627 | 0.00574 | 0.07649 | 0.22% |

[Full validation numerical comparison](selected_fidelity.csv)

## Scope and Attribution Limits

Within the `B` series, `B1`–`B3` supervise only full-input (`TAV`) predictions without a dedicated clean-text loss (`B1` duplicates its single output across the four storage slots; `B2` attaches four separate heads to one shared hidden vector; `B3` and `B4` allocate mutually masked queries over a shared `TAV` text-replay span, with `B4` keeping `T` as a clean text head). Because parameter count, query layout, and auxiliary supervision co-vary across `B1`–`B4`, `C3` serves as the cleanest single-factor test of cross-modal attention isolation, whereas `C1` simultaneously alters RoPE position indexing. In the `D` series, `D1` and `D2` maintain text supervision at the terminal minimum learning rate once the original stage-one text decay schedule finishes.

All ten controls were specified after baseline `CoMoR-OnePass` test scores had been sealed, though no test-split information entered model training, epoch selection, or readout fitting. Bootstrap intervals condition on the three trained deployment seeds and observed test videos without multiplicity adjustment, and native error magnitudes reflect different label ranges on CMU-MOSI (`[-3, 3]`) and CH-SIMS (`[-1, 1]`).

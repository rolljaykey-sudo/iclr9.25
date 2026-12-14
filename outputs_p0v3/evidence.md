# Modality Reliance, Branch Diversity, and Paired Contrasts

The analyses below examine saved test-set predictions on **CMU-MOSI** and **CH-SIMS** across `CoMoR-OnePass` and the ten retrained controls summarized in [report.md](report.md).

## Static Simplex Weights and Output Subsets

On both datasets, cross-validated dynamic routing assigned zero weight to the residual gate (`alpha = 0`), reducing `CoMoR-OnePass` to a static convex combination of its four calibrated coalition heads. The table below lists the out-of-fold simplex weights active when both audio and visual streams are present. Because every coalition branch conditions on the text transcript, the weight assigned to `T` alone does not measure total reliance on text.

| Dataset | T | TA | TV | TAV |
| --- | --- | --- | --- | --- |
| MOSI | 55.81% | 0.00% | 24.76% | 19.42% |
| CH-SIMS | 11.79% | 0.00% | 46.79% | 41.43% |

Holding the trained `CoMoR-OnePass` branch predictions fixed and refitting static simplex weights on training out-of-fold predictions over selected subsets illustrates how the multimodal heads complement `T` at readout time (positive differences indicate higher test error than the full four-head simplex):

| Dataset | Retained outputs | Test MAE | Subset minus full MAE | 95% CI |
| --- | --- | --- | --- | --- |
| MOSI | T | 0.53580 | +0.00558 | [-0.00301, +0.01470] |
| MOSI | T+TAV | 0.52740 | -0.00282 | [-0.00543, -0.00007] |
| MOSI | TV+TAV | 0.54439 | +0.01417 | [+0.00692, +0.02099] |
| MOSI | T+TA+TV | 0.53660 | +0.00638 | [+0.00046, +0.01268] |
| MOSI | T+TA+TV+TAV | 0.53021 | +0.00000 | [+0.00000, +0.00000] |
| CH-SIMS | T | 0.35882 | +0.03820 | [+0.01587, +0.05927] |
| CH-SIMS | T+TAV | 0.32785 | +0.00723 | [-0.00075, +0.01428] |
| CH-SIMS | TV+TAV | 0.31995 | -0.00067 | [-0.00315, +0.00179] |
| CH-SIMS | T+TA+TV | 0.33251 | +0.01189 | [+0.00212, +0.02250] |
| CH-SIMS | T+TA+TV+TAV | 0.32062 | +0.00000 | [+0.00000, +0.00000] |

## Cross-Video Audio-Visual Permutations

To test whether `CoMoR-OnePass` relies on clip-aligned acoustic and visual evidence rather than treating non-verbal tokens as a static bias, we replaced audio, video, or both streams on complete-modality test clips with donor sequences drawn from different source videos while keeping the transcript unchanged. All shifts and MAE deltas are measured against unpermuted predictions from the same execution path.

| Dataset | Clips | Replaced input | Mean abs. prediction shift | MAE increase | 95% CI |
| --- | --- | --- | --- | --- | --- |
| MOSI | 685 | Audio | 0.02757 | +0.00205 | [-0.00071, +0.00484] |
| MOSI | 685 | Video | 0.07719 | +0.00717 | [+0.00012, +0.01368] |
| MOSI | 685 | Audio and video | 0.08388 | +0.00976 | [+0.00125, +0.01800] |
| CH-SIMS | 457 | Audio | 0.04817 | +0.00841 | [+0.00198, +0.01496] |
| CH-SIMS | 457 | Video | 0.16835 | +0.06315 | [+0.04272, +0.08344] |
| CH-SIMS | 457 | Audio and video | 0.17495 | +0.07014 | [+0.04973, +0.09031] |

The same donor swaps also verify cross-modal branch isolation: in `CoMoR-OnePass`, replacing video leaves `TA` numerically unchanged (`0.000000`) and replacing audio leaves `TV` unchanged (`0.000000`), whereas relaxing the block-structured mask in `C1`–`C3` induces non-trivial cross-modal shifts in both branches. Whether strict branch isolation lowers fused test error is a separate empirical question addressed by the test-MAE comparisons in [report.md](report.md).

| Dataset | Architecture | `TA` shift under video swap | `TV` shift under audio swap |
| --- | --- | --- | --- |
| MOSI | CoMoR-OnePass | 0.000000 | 0.000000 |
| MOSI | C1 | 0.072591 | 0.102891 |
| MOSI | C2 | 0.060781 | 0.062128 |
| MOSI | C3 | 0.056715 | 0.037884 |
| CH-SIMS | CoMoR-OnePass | 0.000000 | 0.000000 |
| CH-SIMS | C1 | 0.077169 | 0.160728 |
| CH-SIMS | C2 | 0.059223 | 0.063581 |
| CH-SIMS | C3 | 0.032998 | 0.059451 |

[Per-branch swap shifts and bootstrap intervals](swap_summary.csv)

## Pairwise Branch Error Correlation

On complete-modality test clips, we computed pairwise Pearson correlations among the per-clip absolute errors `|y_hat - y|` of the four output slots across all six branch pairs and averaged across the three deployment seeds. Lower correlation indicates less synchronous error magnitudes across branches—most notably on CH-SIMS, where `CoMoR-OnePass` (`0.674`) and `C3` (`0.684`) exhibit substantially more diverse branch errors than four unmasked `TAV` queries (`B3`, `0.946`) or a text head paired with three `TAV` queries (`B4`, `0.785`). Error diversity alone, however, does not guarantee a commensurate reduction in fused MAE.

| Dataset | Architecture | Clips | Mean pairwise error correlation |
| --- | --- | --- | --- |
| MOSI | CoMoR-OnePass | 685 | 0.825 |
| MOSI | B3 | 685 | 0.972 |
| MOSI | B4 | 685 | 0.848 |
| MOSI | C3 | 685 | 0.824 |
| CH-SIMS | CoMoR-OnePass | 457 | 0.674 |
| CH-SIMS | B3 | 457 | 0.946 |
| CH-SIMS | B4 | 457 | 0.785 |
| CH-SIMS | C3 | 457 | 0.684 |

[Seed-level pairwise error correlations](error_correlations.csv)

## Paired Control Contrasts

Differences below report `MAE(first) - MAE(second)`, so positive values favor the second model in each pair. Note that `B3 - B4` simultaneously varies clean-text supervision, query count, and text gradient routing, while contrasts between continuous training and stage-two freezing also change total text-supervision epochs.

| Dataset | Contrast | Architectural / training factor | MAE difference | 95% CI |
| --- | --- | --- | --- | --- |
| MOSI | B3 - B4 | Four full-input queries vs. dedicated text head with three full-input queries | +0.03850 | [+0.01951, +0.05929] |
| MOSI | B4 - CoMoR-OnePass | Three full-input multimodal queries vs. coalition-masked queries with text head retained | +0.00066 | [-0.00480, +0.00578] |
| MOSI | C3 - CoMoR-OnePass | Cross-modal access opened for TA and TV queries | +0.00189 | [-0.00266, +0.00645] |
| MOSI | D1 - D2 | Unblocked vs. blocked text K/V gradients under continuous joint training | -0.00354 | [-0.00783, +0.00073] |
| MOSI | D3 - CoMoR-OnePass | Unblocked vs. blocked text K/V gradients under two-stage text freezing | -0.00192 | [-0.00590, +0.00226] |
| MOSI | D1 - D3 | Continuous joint training vs. two-stage text freezing with K/V gradients enabled | +0.00078 | [-0.00345, +0.00490] |
| MOSI | D2 - CoMoR-OnePass | Continuous joint training vs. two-stage text freezing with K/V gradients blocked | +0.00239 | [-0.00148, +0.00646] |
| CH-SIMS | B3 - B4 | Four full-input queries vs. dedicated text head with three full-input queries | +0.00165 | [-0.00971, +0.01369] |
| CH-SIMS | B4 - CoMoR-OnePass | Three full-input multimodal queries vs. coalition-masked queries with text head retained | +0.01644 | [+0.00347, +0.02927] |
| CH-SIMS | C3 - CoMoR-OnePass | Cross-modal access opened for TA and TV queries | +0.00226 | [-0.00567, +0.00964] |
| CH-SIMS | D1 - D2 | Unblocked vs. blocked text K/V gradients under continuous joint training | -0.00518 | [-0.01352, +0.00340] |
| CH-SIMS | D3 - CoMoR-OnePass | Unblocked vs. blocked text K/V gradients under two-stage text freezing | +0.00116 | [-0.00769, +0.00912] |
| CH-SIMS | D1 - D3 | Continuous joint training vs. two-stage text freezing with K/V gradients enabled | -0.00542 | [-0.01265, +0.00267] |
| CH-SIMS | D2 - CoMoR-OnePass | Continuous joint training vs. two-stage text freezing with K/V gradients blocked | +0.00092 | [-0.00325, +0.00528] |

[Per-seed paired differences](paired_controls.csv)

All paired contrasts above are post-hoc analyses computed by averaging per-clip error differences across the three deployment seeds and drawing 5,000 source-video-clustered bootstrap resamples (conditioned on fixed training seeds and donor pairings, without multiplicity adjustment).

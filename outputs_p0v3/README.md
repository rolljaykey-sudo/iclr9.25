# Controlled Architecture Ablations on CMU-MOSI and CH-SIMS

This directory contains the evaluation artifacts, training receipts, and post-hoc intervention records for a controlled ablation study of `CoMoR-OnePass` on **CMU-MOSI** and **CH-SIMS**.

Because `CoMoR-OnePass` combines several architectural and optimization choices in a single `Qwen2.5-7B` forward pass—coalition-specific attention masks, dedicated text supervision, detached text key/value (`K/V`) states, and two-stage text freezing—we retrained ten matched controls (`B1`–`B4`, `C1`–`C3`, `D1`–`D3`) to test which components drive test-set accuracy and which primarily enforce structural isolation. Every control was trained across five source-video-grouped folds and three deployment seeds (`1111`, `2222`, `3333`) per dataset under the same epoch budgets as `CoMoR-OnePass` (160 training runs and 20 held-out evaluations in total), with static simplex weights fitted separately on out-of-fold training predictions.

## Summary of Test MAE

Values report native-scale test MAE averaged across the three deployment seeds (lower is better). Because the learned dynamic routing weight collapsed to zero on both datasets in `CoMoR-OnePass`, both the `CoMoR-OnePass` reference and all ten controls use out-of-fold static simplex fusion.

| Configuration | CMU-MOSI | CH-SIMS |
| --- | ---: | ---: |
| CoMoR-OnePass internal text head (`T`) | 0.53580 | 0.35882 |
| B1 · Single full-input (`TAV`) head | 0.55696 | 0.34894 |
| B2 · Four heads sharing one full-input hidden state | 0.56993 | 0.33666 |
| B3 · Four independent full-input queries | 0.56938 | 0.33871 |
| B4 · Text head + three full-input queries | 0.53088 | 0.33706 |
| C3 · Cross-modal access opened for `TA` and `TV` queries | 0.53211 | 0.32288 |
| D2 · Continuous joint training with text `K/V` gradients blocked | 0.53260 | 0.32154 |
| CoMoR-OnePass static fusion (`T + TA + TV + TAV`) | 0.53021 | 0.32062 |

### Main Takeaways

1. **Multimodal contribution and branch specialization (`B1`–`B4`)**: Replacing all specialized branches with unmasked full-input heads (`B1`, `B3`) degrades test MAE on both datasets. Retaining the dedicated text head while converting the remaining three queries to full-input multimodal queries (`B4`) matches `CoMoR-OnePass` on CMU-MOSI (`+0.00066` MAE, 95% CI `[-0.00480, +0.00578]`) but trails `CoMoR-OnePass` on CH-SIMS by `0.01644` MAE (`[+0.00347, +0.02927]`), accompanied by higher inter-branch error correlation (`0.785` in `B4` vs. `0.674` in `CoMoR-OnePass`).
2. **Attention visibility and gradient firewalls (`C1`–`C3`, `D1`–`D3`)**: Cross-video modality swaps and LoRA gradient measurements confirm that `CoMoR-OnePass` prevents cross-modal forward leakage into `TA`/`TV` and eliminates multimodal gradient flow into text `K/V` adapters. Relaxing either constraint in isolation, however, yields 95% test-MAE intervals that span zero on both benchmarks.
3. **Packed single-pass throughput**: On a single RTX 3090, `OnePass` achieves median speedups of `1.17x`, `1.62x`, and `2.26x` over four-view batched execution (`Batch4`) at batch sizes `1`, `4`, and `8`, while keeping numerical deviations from unpacked bf16 execution small.

## Directory Contents

| Path | Description |
| --- | --- |
| [findings.md](findings.md) | Concise synthesis of empirical findings and attribution limits |
| [report.md](report.md) | Full quantitative tables covering all 10 controls, LoRA gradients, 15 output subsets, polarity corrections, and GPU benchmarks |
| [evidence.md](evidence.md) | Static fusion weights, cross-video modality permutations, branch error correlations, and paired control contrasts |
| [comparisons.csv](comparisons.csv) | Per-seed validation/test MAE, branch scores, and bootstrap confidence intervals across all 20 control evaluations |
| [paired_controls.csv](paired_controls.csv) | Seed-level MAE differences and 5,000-draw paired bootstrap intervals for targeted architectural contrasts |
| [receipts/](receipts/) | SHA-256-linked training histories, out-of-fold readout weights, and assessment records (`160` fits + `20` evaluations) |
| [efficiency/](efficiency/) | Raw interleaved RTX 3090 latency, throughput, peak memory, and FLOPs observations across sequence-length quantiles |

## Standalone Integrity Check

All 160 fit receipts, source digests, readout hashes, and reported summary metrics can be verified from the repository root using only the Python 3.10+ standard library (no datasets, checkpoints, or GPU required):

```bash
python -B -m p0v3.check_release
```

See [`../p0v3/README.md`](../p0v3/README.md) for experimental design details and full rerun instructions.

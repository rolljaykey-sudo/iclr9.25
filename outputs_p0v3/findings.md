# Empirical Findings from the CoMoR-OnePass Ablation Study

This note summarizes the controlled ablation experiments on **CMU-MOSI** and **CH-SIMS**. Each of the ten architectural and training controls (`B1`–`B4`, `C1`–`C3`, `D1`–`D3`) was retrained from scratch across five source-video-grouped training folds and three deployment seeds (`1111`, `2222`, `3333`) per dataset, totaling 160 training runs and 20 evaluations. Because the learned dynamic router coefficient in `CoMoR-OnePass` converged to zero on both datasets, all comparisons below use `CoMoR-OnePass` static simplex fusion as the baseline.

Overall, the experiments show that `CoMoR-OnePass` extracts clear multimodal gains on CH-SIMS—where coalition-structured branches outperform an otherwise matched multi-query design with a dedicated text head (`B4`)—and delivers substantial throughput gains over multi-pass or batched multi-view inference. At the same time, neither benchmark provides evidence that strict intra-suffix attention isolation (`C1`–`C3`) or the text `K/V` gradient firewall and two-stage freeze (`D1`–`D3`) is individually necessary for final test MAE once the dedicated text head and coalition readout layout are in place.

## Modality Reliance in the Baseline Model

| Test metric | MOSI | CH-SIMS |
| --- | ---: | ---: |
| CoMoR-OnePass internal text head (`T`) MAE | 0.53580 | 0.35882 |
| CoMoR-OnePass static fusion MAE | 0.53021 | 0.32062 |
| Fusion MAE reduction relative to `T` | 0.00558 [-0.00301, 0.01470] | 0.03820 [0.01587, 0.05927] |
| Polarity accuracy change relative to `T` | +0.05 pp | +3.94 pp |
| MAE increase under joint audio-visual permutation | 0.00976 [0.00125, 0.01800] | 0.07014 [0.04973, 0.09031] |

Here the `T` head comes from the jointly trained `CoMoR-OnePass` checkpoint, whereas the permutation test holds the transcript fixed and substitutes audio and video streams from mismatched source videos on complete-modality clips. The two comparisons therefore probe slightly different questions: whether the fused readout improves over the model's own text anchor, and whether clip-aligned non-verbal signals influence the fused prediction.

On CMU-MOSI, substituting mismatched audio and video increases test MAE (`+0.00976`), confirming that the fused output depends on aligned non-verbal inputs, though the net MAE gain of static fusion over the internal text head (`0.00558`) has a confidence interval spanning zero. On CH-SIMS, multimodal fusion yields a clear improvement in both MAE (`0.03820`) and binary polarity accuracy (`+3.94` percentage points), correcting an average of 35 text-head errors per seed while introducing 17 new errors. When restricted to the 83 CH-SIMS test clips where human text annotations oppose at least one nonzero audio or visual annotation, however, the net polarity change is `-0.40` percentage points with an interval spanning zero—indicating that the aggregate gain reflects general multimodal integration rather than targeted resolution of inter-modal polarity conflict.

## Component-Level Evidence

### Coalition division vs. unmasked multi-head baselines (`B1`–`B4`)

Compared against a single full-input head (`B1`) and four independent full-input queries (`B3`), `CoMoR-OnePass` achieves lower test MAE on both CMU-MOSI and CH-SIMS, with all four paired 95% confidence intervals strictly above zero. Because `B1`–`B3` also omit dedicated text-only supervision, part of that gap reflects the presence of a clean text anchor (`B2`, which places four heads on a single shared full-input hidden state, also has a confidence interval spanning zero on CH-SIMS).

`B4` isolates the role of multimodal branch specialization more closely by preserving the clean text head and its supervision while replacing `TA`, `TV`, and `TAV` with three independent full-input (`TAV`) queries. Relative to `CoMoR-OnePass`, `B4` increases test MAE by `0.00066` (`[-0.00480, 0.00578]`) on CMU-MOSI and by `0.01644` (`[0.00347, 0.02927]`) on CH-SIMS, with all three deployment seeds favoring `CoMoR-OnePass` on CH-SIMS. Consistent with stronger ensemble diversity among specialized coalitions, mean pairwise correlation of per-clip branch absolute errors on CH-SIMS drops from `0.785` in `B4` to `0.674` in `CoMoR-OnePass`. Because `B4` also alters query positions and shares a single `TAV` text-replay span across its three multimodal queries, this gain reflects the combined coalition layout rather than attention masking alone.

### Strict cross-modal attention isolation (`C1`–`C3`)

Opening cross-modal visibility so that `TA` can attend to visual tokens and `TV` can attend to audio tokens (`C3`) makes both branches demonstrably sensitive to the opposite modality under cross-video swaps, whereas the corresponding perturbations produce exact zero shift in `CoMoR-OnePass`. Despite verifying the structural firewall, `C3` yields test-MAE differences relative to `CoMoR-OnePass` whose 95% intervals span zero on both datasets; relaxing causal structure more broadly in `C1` and `C2` similarly shows no consistent accuracy penalty or gain.

### Text `K/V` gradient blocking and two-stage text freezing (`D1`–`D3`)

Direct LoRA gradient probes during deployment training confirm that detaching clean text `K/V` states (`D2`) reduces multimodal-loss gradients on text-branch LoRA parameters to exact zero across all observed batches, whereas unblocked training (`D1`, `D3`) produces occasional negative cosine similarity between text and multimodal updates. Even so, paired test-MAE differences between `D1`–`D3` and `CoMoR-OnePass` all have 95% confidence intervals spanning zero, so gradient blocking and early text freezing cannot be claimed as necessary for test accuracy on these two benchmarks.

### Post-hoc subset selection and inference throughput

When refitting static simplex weights over subsets of the four frozen `CoMoR-OnePass` heads on out-of-fold training predictions, dropping `TAV` entirely raises test error on both datasets. Retaining only `T + TAV` reaches `0.52740` MAE on CMU-MOSI (vs. `0.53021` for all four heads), while `TV + TAV` reaches `0.31995` on CH-SIMS (vs. `0.32062`); these post-hoc refits measure inference-time output selection rather than the effect of removing branches during joint training. On an RTX 3090, `OnePass` achieves median speedups of `1.17`, `1.62`, and `2.26` over four-view batched inference (`Batch4`) at batch sizes `1`, `4`, and `8` (excluding tokenization, host-device transfer, and final linear mixing), though running a single `TAV` head alone naturally remains faster.

## Statistical Scope and Provenance

Each control used the exact fold splits and two-clock epoch schedules established by `CoMoR-OnePass`, fitting its own calibration and static simplex weights strictly on training out-of-fold predictions. Reported 95% confidence intervals come from 5,000 source-video-clustered paired bootstrap draws computed on seed-averaged per-clip error differences. Because the control matrix was formulated after observing baseline `CoMoR-OnePass` test performance, these contrasts constitute post-hoc analyses without multiple-testing correction; intervals spanning zero indicate inconclusive differences rather than statistical equivalence, and native MAE scales differ between CMU-MOSI (`[-3, 3]`) and CH-SIMS (`[-1, 1]`).

During CH-SIMS cluster runs, a temporary filesystem quota interruption affected several jobs; interrupted tasks with complete epoch snapshots were resumed deterministically, those without snapshots were restarted cleanly, and all historical failure notes were preserved alongside the final verified audit (`verified.json`) covering epoch counts, SHA-256 file digests, and paired sample IDs.

[Full quantitative report](report.md) · [Modality swaps, error correlations, and paired contrasts](evidence.md) · [Per-seed control scores](comparisons.csv) · [Release audit status](verified.json) · [Code and reproduction notes](../p0v3/README.md)

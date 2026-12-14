# CoMoR-OnePass: Single-Pass Multimodal Sentiment Analysis with Coalition Masking

This repository contains the implementation, evaluation artifacts, and controlled ablation studies for **CoMoR-OnePass**, a single-pass multimodal sentiment analysis architecture built on a frozen `Qwen2.5-7B` backbone.

Earlier LLM-based multimodal sentiment routers—including the multi-pass generative formulation in `CoMoR` (ICLR) and dual-backbone `2×7B` ensembles—either require multiple forward passes and autoregressive text decoding or maintain separate language models for unimodal and multimodal streams. `CoMoR-OnePass` packs a clean transcript prefix and an audio-visual coalition suffix into a single non-generative forward pass, producing four calibrated distributional sentiment readouts (`{T, TA, TV, TAV}`) simultaneously while isolating the pure-text anchor from multimodal attention and gradient interference.

## Test-Set Performance Across Four Benchmarks

All `CoMoR-OnePass` models were trained across three deployment seeds (`1111`, `2222`, `3333`) using validation-only checkpoint selection and 5-fold source-video-grouped out-of-fold readout fitting. Full comparisons against additional non-LLM and LLM-adapter baselines are provided in [`outputs_stage3_v3/paper_external_comparison.md`](outputs_stage3_v3/paper_external_comparison.md) and [`outputs_stage3_v3/test_summary.md`](outputs_stage3_v3/test_summary.md); per-seed records for same-backbone (`Qwen2.5-7B`) reproductions of `MSE-Router` and `SentiLLM`—including a separate aligned CMU-MOSI run excluded from the unaligned table below—are archived in [`outputs_stage3_v3/qwen25_7b_baselines/`](outputs_stage3_v3/qwen25_7b_baselines/README.md).

| Dataset (Test) | Method | MAE ↓ | Corr ↑ | Acc2 (%) ↑* | F1 (%) ↑* | Acc5 (%) ↑ | Acc7 / Acc3 (%) ↑ |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CMU-MOSI** (n = 686) | Self-MM | 0.708 | 0.796 | 85.46 | 85.43 | 53.47 | 46.67 (Acc7) |
| **CMU-MOSI** (n = 686) | MSE-Adapter (ChatGLM3-6B) | 0.672 ± 0.012 | 0.834 | 88.38 | 88.30 | 55.66 | 46.38 (Acc7) |
| **CMU-MOSI** (n = 686) | CoMoR (ICLR, ChatGLM3-6B) | 0.581 ± 0.013 | 0.864 | 89.28 | 89.21 | 59.96 | 52.43 (Acc7) |
| **CMU-MOSI** (n = 686) | MSE-Router (Qwen2.5-7B) | 0.5613 ± 0.0088 | 0.8749 | 87.55 | 87.39 | **61.13** | **52.97** (Acc7) |
| **CMU-MOSI** (n = 686) | SentiLLM (Qwen2.5-7B) | 0.5852 ± 0.0171 | 0.8747 | **89.68** | **89.69** | 57.92 | 49.27 (Acc7) |
| **CMU-MOSI** (n = 686) | **CoMoR-OnePass (Qwen2.5-7B)** | **0.530 ± 0.005** | **0.894** | 89.63 | 89.65 | 60.98 | 52.19 (Acc7) |
| **CMU-MOSEI** (n = 4,659) | CENET | 0.526 | 0.778 | 86.38 / 83.52 | 86.32 / 83.85 | 56.15 | 54.26 (Acc7) |
| **CMU-MOSEI** (n = 4,659) | MSE-Adapter (ChatGLM3-6B) | 0.516 ± 0.018 | 0.786 | 74.80 / 86.61 | 75.01 / 86.31 | 56.89 | 54.81 (Acc7) |
| **CMU-MOSEI** (n = 4,659) | CoMoR (ICLR, ChatGLM3-6B) | 0.493 ± 0.003 | 0.796 | 75.08 / **86.88** | 75.33 / **86.72** | 57.78 | 55.92 (Acc7) |
| **CMU-MOSEI** (n = 4,659) | SentiLLM (Qwen2.5-7B) | 0.4974 ± 0.0034 | 0.8094 | 87.50 / 82.81 | 87.50 / 83.32 | 57.59 | 55.76 (Acc7) |
| **CMU-MOSEI** (n = 4,659) | **CoMoR-OnePass (Qwen2.5-7B)** | **0.460 ± 0.0004** | **0.838** | **89.16** / 85.66 | **89.12** / 85.97 | **59.87** | **57.84** (Acc7) |
| **CH-SIMS** (n = 457) | MTFN | 0.395 | 0.666 | 81.09 | 81.01 | 40.31 | 68.80 (Acc3) |
| **CH-SIMS** (n = 457) | MSE-Adapter (ChatGLM3-6B) | 0.395 ± 0.022 | 0.626 | 79.47 | 77.39 | 41.62 | 62.80 (Acc3) |
| **CH-SIMS** (n = 457) | CoMoR (ICLR, ChatGLM3-6B) | 0.349 ± 0.009 | 0.684 | 81.98 | 80.82 | 48.14 | 66.89 (Acc3) |
| **CH-SIMS** (n = 457) | SentiLLM (Qwen2.5-7B) | 0.4238 ± 0.0095 | 0.6207 | 79.80 | 79.71 | 40.92 | 67.54 (Acc3) |
| **CH-SIMS** (n = 457) | **CoMoR-OnePass (Qwen2.5-7B)** | **0.321 ± 0.004** | **0.765** | **84.83** | **85.06** | **53.76** | **73.89** (Acc3) |
| **CH-SIMS v2** (n = 1,034) | MulT | 0.291 | 0.738 | 80.68 | 80.73 | 54.81 | 73.19 (Acc3) |
| **CH-SIMS v2** (n = 1,034) | MSE-Adapter (ChatGLM3-6B) | 0.306 ± 0.023 | 0.705 | 81.43 | 81.30 | 53.91 | 75.22 (Acc3) |
| **CH-SIMS v2** (n = 1,034) | CoMoR (ICLR, ChatGLM3-6B) | 0.271 ± 0.010 | 0.752 | 83.88 | 83.76 | 58.38 | 77.53 (Acc3) |
| **CH-SIMS v2** (n = 1,034) | MSE-Router (Qwen2.5-7B) | 0.2847 ± 0.0081 | 0.7277 | 82.33 | 82.15 | 58.03 | 76.47 (Acc3) |
| **CH-SIMS v2** (n = 1,034) | SentiLLM (Qwen2.5-7B) | 0.3146 ± 0.0031 | 0.6984 | 78.92 | 79.00 | 50.19 | 72.99 (Acc3) |
| **CH-SIMS v2** (n = 1,034) | **CoMoR-OnePass (Qwen2.5-7B)** | **0.242 ± 0.005** | **0.794** | **84.72** | **84.80** | **62.99** | **78.72** (Acc3) |

*\*`Acc2` and `F1` follow standard MMSA definitions: `Non0` on CMU-MOSI, `Non0 / Has0` on CMU-MOSEI, and `Mult_acc_2 / F1_score` on CH-SIMS and CH-SIMS v2.*

## Controlled Architecture Ablations (CMU-MOSI and CH-SIMS)

[Directory overview](outputs_p0v3/README.md) · [Empirical findings](outputs_p0v3/findings.md) · [Full report](outputs_p0v3/report.md) · [Modality swaps and paired contrasts](outputs_p0v3/evidence.md) · [Per-seed CSV](outputs_p0v3/comparisons.csv) · [Ablation code & verifier](p0v3/README.md)

To separate the effects of coalition query structure, cross-modal attention masking, text `K/V` gradient detachment, and two-stage text freezing, ten retrained controls (`B1`–`B4`, `C1`–`C3`, `D1`–`D3`) were evaluated across five source-video-grouped folds and three deployment seeds per dataset (160 fits and 20 held-out evaluations). Because dynamic routing converged to zero mixing weight on both datasets in `CoMoR-OnePass`, both the `CoMoR-OnePass` baseline and all controls below use out-of-fold static simplex fusion (seed-averaged test MAE, lower is better):

| Configuration | CMU-MOSI | CH-SIMS |
| --- | ---: | ---: |
| CoMoR-OnePass internal text head (`T`) | 0.53580 | 0.35882 |
| B1 · Single full-input head | 0.55696 | 0.34894 |
| B2 · Four heads on one full-input representation | 0.56993 | 0.33666 |
| B3 · Four independent full-input queries | 0.56938 | 0.33871 |
| B4 · Text head and three full-input queries | 0.53088 | 0.33706 |
| CoMoR-OnePass (static simplex fusion) | 0.53021 | 0.32062 |

On CH-SIMS, `CoMoR-OnePass` outperforms `B4` by `0.01644` MAE (95% paired bootstrap CI `[0.00347, 0.02927]`) and reduces inter-branch absolute-error correlation from `0.785` to `0.674`, whereas on CMU-MOSI the `B4 - CoMoR-OnePass` interval spans zero. Cross-video modality permutations (`C1`–`C3`) and LoRA gradient probes (`D1`–`D3`) verify that the 4D mask and `K/V` detach eliminate cross-modal forward shifts and multimodal-to-text LoRA gradients as designed, though relaxing either constraint in isolation yields test-MAE intervals that span zero. On an RTX 3090, `OnePass` runs `1.17x` to `2.26x` faster than four-view batched execution (`Batch4`) across batch sizes `1` to `8`.

## Architecture Overview (`comor_v2/stage3_v3/`)

- **Block-masked single-pass coalition decoder (`comor_v2/stage3_v3/model.py`)**: Concatenates the clean transcript prefix `[B_T, X, P_T]` with the multimodal coalition suffix `[B_M, A1..4, V1..4 | Q_A, R_A | Q_V, R_V | tail32(X), Q_AV, R_AV]` in a single `Qwen2.5-7B` forward pass. A 4D boolean attention mask, detached clean-prefix `K/V` states, and role-indexed upper-layer `Q/V` LoRA adapters keep the `T` anchor invariant to audio-visual inputs while producing distributional logits over `{T, TA, TV, TAV}`.
- **Multi-scale differential temporal encoder (`comor_v2/stage3_v3/encoder.py`)**: Extracts 96 temporal patches augmented with lag-1 and lag-4 RMS temporal differences via dilated depthwise-separable 1D convolutions (`96d` audio, `192d` vision), refreshing coalition readout states across transformer blocks `14..17` through vectorized bf16 `SiteRefresh` modules.
- **Two-clock optimization and subset dropout (`comor_v2/stage3_v3/training.py`)**: Trains LoRA adapters, temporal encoders, and distributional HL-Gauss readout heads on frozen `Qwen2.5-7B` weights using structured subset dropout (SSD), a `SoftMin` specialist competition term, and an earlier freeze horizon for the text anchor (`K_T < K_M`) tracked with `EMA_T`.
- **Out-of-fold coalition calibration and readout (`comor_v2/stage3_v3/readout.py`)**: Fits temperature scaling, affine score calibration, static simplex weights, and bounded `C + U` routing gates (`15` 1D Wasserstein/polarity-opposition features, `8` predictive-entropy/zero-crossing ambiguity features, and `4` modality presence/quality indicators) on 5-fold source-video-grouped training OOF predictions.

## Repository Layout

- `comor_v2/stage3_v3/`: Core `CoMoR-OnePass` model, temporal encoder, training loop, OOF readout fitter, and grouped task runner (earlier developmental iterations `stage15`–`stage3_pure` are retained under `comor_v2/` for baseline reproduction and protocol hash continuity; see [`docs/archive/`](docs/archive/README.md)).
- `p0v3/` and `outputs_p0v3/`: Retrained 10-control architecture ablation suite, RTX 3090 execution-path benchmarks, SHA-256-verified training/assessment receipts, and English empirical reports.
- `outputs_stage3_v3/`: Four-dataset validation and test summaries, external baseline comparison tables, RTX 3090 latency profiles, protocol manifest (`onepass_v3/protocol.json`), and per-seed `.npz` prediction tables (checkpoint `.pt` weights are omitted via `.gitignore`).
- `scripts/` and `tests/`: Multi-GPU task-queue workers (`scripts/run_s3_v3.py`), locked test-set evaluator (`scripts/eval_s3_v3_test.py`), portable Slurm templates, and CPU unit/contract test suites (`tests/test_s3_v3.py`).

## Verification and Reproduction

```bash
# 1. Verify all 160 ablation fit receipts, SHA-256 digests, and reported table values (Python 3.10+ stdlib only)
python -B -m p0v3.check_release

# 2. Run CPU unit tests for 4D mask causality, K/V gradient isolation, two-clock resumption, and readout contracts
CUDA_VISIBLE_DEVICES='' python -B -m unittest tests/test_s3_v3.py -v

# 3. Run grouped training and validation workers on an allocated GPU (accesses train/valid splits only)
python -B scripts/run_s3_v3.py --datasets mosi,sims,simsv2,mosei

# 4. Evaluate locked deployment checkpoints on the held-out test splits once validation receipts are complete
python -B scripts/eval_s3_v3_test.py --datasets mosi,mosei,sims,simsv2
```

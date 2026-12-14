# CoMoR-OnePass v3 — Single-Pass Coalition-Masked Multimodal Sentiment Analysis

This branch archives the **`CoMoR-OnePass v3`** codebase (`comor_v2/stage3_v3/`), unit/causality tests (`tests/test_s3_v3.py`), training & read-only evaluation scripts (`scripts/run_s3_v3.py`, `scripts/eval_s3_v3_test.py`), and complete 4-dataset **Official Validation** & **Official Test** result artifacts (`outputs_stage3_v3/`).

## P0 architecture ablations on MOSI and CH-SIMS

[Findings](outputs_p0v3/findings.md) · [Full report](outputs_p0v3/report.md) · [Paired analyses](outputs_p0v3/evidence.md) · [Results CSV](outputs_p0v3/comparisons.csv) · [Code and verification](p0v3/README.md)

Ten controls were trained on each dataset with five grouped folds and three deployment seeds. Both V3 baselines use static fusion with zero dynamic router mixing. Test MAE is averaged across seeds. Lower values are better.

| Model | MOSI | CH-SIMS |
| --- | ---: | ---: |
| V3 text head | 0.53580 | 0.35882 |
| B1 · Single full-input head | 0.55696 | 0.34894 |
| B2 · Four heads on one full-input representation | 0.56993 | 0.33666 |
| B3 · Four full-input queries | 0.56938 | 0.33871 |
| B4 · Text head and three full-input queries | 0.53088 | 0.33706 |
| V3 · Static fusion | 0.53021 | 0.32062 |

V3 improved on B4 by 0.01644 MAE on CH-SIMS (95% paired interval 0.00347 to 0.02927). The MOSI interval included zero. The visibility and gradient controls demonstrate branch isolation, with no clear MAE advantage for those constraints in isolation. The linked reports include all controls, uncertainty estimates and limitations.

---

## 1. Core Architecture (`comor_v2/stage3_v3/`)

- **Asymmetric 4D Coalition-Masked Single-Pass Decoder (`comor_v2/stage3_v3/model.py`)**:
  - Packs the clean text prefix `[B_T, X, P_T]` and multimodal coalition suffix `[B_M, A1..4, V1..4 | Q_A, R_A | Q_V, R_V | tail32(X), Q_AV, R_AV]` into **one cache-free `Qwen2.5-7B` forward pass**.
  - Enforces a 4D block-causal boolean permission mask + detached clean K/V backward firewall + role-split Q/V LoRA adapters so that multimodal tokens exert **zero forward attention leakage and zero backward gradient interference** on the pure-text anchor `T`, while natively producing 4 coalition distributions `{T, TA, TV, TAV}` in a single pass.
- **Multi-Scale Differential Temporal Evidence & Mid-Layer Site Refresh (`comor_v2/stage3_v3/encoder.py`)**:
  - Encodes 96 temporal patches with lag-1/lag-4 RMS temporal differences and multi-scale dilated depthwise-separable Conv1d (`96d` audio, `192d` vision), and refreshes coalition readout sites across middle blocks `14..17` via vectorized BF16 `SiteRefresh`.
- **Two-Clock SSD & SoftMin Coalition Specialization (`comor_v2/stage3_v3/training.py`)**:
  - Trained 100% from scratch on frozen `Qwen2.5-7B` (zero external teacher or distillation) with structured subset dropout (SSD), `SoftMin` specialist competition loss, and two-clock `EMA_T` freezing (`K_T < K_M`).
- **Explicit `C + U` Coalition Calibration & Readout (`comor_v2/stage3_v3/readout.py`)**:
  - Strictly consumes only the 27-feature explicit allowlist (`15` 1-D Wasserstein/opposition conflict features `C` + `8` predictive entropy/cross-zero ambiguity features `U` + `4` modality presence/quality indicators; zero hidden-state vectors), fitted exclusively on 5-fold source-video-grouped training OOF predictions.

---

## 2. Official Test Set Results vs. External Baselines & ICLR `CoMoR`

Full comparison tables across all external baselines are saved in [`outputs_stage3_v3/paper_external_comparison.md`](outputs_stage3_v3/paper_external_comparison.md) and [`outputs_stage3_v3/test_summary.md`](outputs_stage3_v3/test_summary.md) (3 deployment seeds `1111, 2222, 3333`, strict validation-only model selection, zero test tuning):

[MSE-Router and SentiLLM results](outputs_stage3_v3/qwen25_7b_baselines/README.md) include per-seed scores and standard deviations. The table uses unaligned inputs. The aligned SentiLLM MOSI run is reported separately.

| Dataset (`Test`) | Model | `MAE` ↓ | `Corr` ↑ | `Acc2` (%) ↑* | `F1` (%) ↑* | `Acc5` (%) ↑ | `Acc7` / `Acc3` (%) ↑ |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CMU-MOSI** (`n=686`) | Self-MM | `0.708` | `0.796` | `85.46` | `85.43` | `53.47` | `46.67` (`Acc7`) |
| **CMU-MOSI** (`n=686`) | MSE-Adapter (`ChatGLM3-6B`) | `0.672 ± 0.012` | `0.834` | `88.38` | `88.30` | `55.66` | `46.38` (`Acc7`) |
| **CMU-MOSI** (`n=686`) | CoMoR (ICLR, `ChatGLM3-6B`) | `0.581 ± 0.013` | `0.864` | `89.28` | `89.21` | `59.96` | `52.43` (`Acc7`) |
| **CMU-MOSI** (`n=686`) | MSE-Router (`Qwen2.5-7B`) | `0.5613 ± 0.0088` | `0.8749` | `87.55` | `87.39` | **`61.13`** | **`52.97`** (`Acc7`) |
| **CMU-MOSI** (`n=686`) | SentiLLM (`Qwen2.5-7B`) | `0.5852 ± 0.0171` | `0.8747` | **`89.68`** | **`89.69`** | `57.92` | `49.27` (`Acc7`) |
| **CMU-MOSI** (`n=686`) | **CoMoR-OnePass v3 (`Qwen2.5-7B`)** | **`0.530 ± 0.005`** | **`0.894`** | `89.63` | `89.65` | `60.98` | `52.19` (`Acc7`) |
| **CMU-MOSEI** (`n=4,659`) | CENET | `0.526` | `0.778` | `86.38` / `83.52` | `86.32` / `83.85` | `56.15` | `54.26` (`Acc7`) |
| **CMU-MOSEI** (`n=4,659`) | MSE-Adapter (`ChatGLM3-6B`) | `0.516 ± 0.018` | `0.786` | `74.80` / `86.61` | `75.01` / `86.31` | `56.89` | `54.81` (`Acc7`) |
| **CMU-MOSEI** (`n=4,659`) | CoMoR (ICLR, `ChatGLM3-6B`) | `0.493 ± 0.003` | `0.796` | `75.08` / **`86.88`** | `75.33` / **`86.72`** | `57.78` | `55.92` (`Acc7`) |
| **CMU-MOSEI** (`n=4,659`) | SentiLLM (`Qwen2.5-7B`) | `0.4974 ± 0.0034` | `0.8094` | `87.50` / `82.81` | `87.50` / `83.32` | `57.59` | `55.76` (`Acc7`) |
| **CMU-MOSEI** (`n=4,659`) | **CoMoR-OnePass v3 (`Qwen2.5-7B`)** | **`0.460 ± 0.0004`** | **`0.838`** | **`89.16`** / `85.66` | **`89.12`** / `85.97` | **`59.87`** | **`57.84`** (`Acc7`) |
| **CH-SIMS** (`n=457`) | MTFN | `0.395` | `0.666` | `81.09` | `81.01` | `40.31` | `68.80` (`Acc3`) |
| **CH-SIMS** (`n=457`) | MSE-Adapter (`ChatGLM3-6B`) | `0.395 ± 0.022` | `0.626` | `79.47` | `77.39` | `41.62` | `62.80` (`Acc3`) |
| **CH-SIMS** (`n=457`) | CoMoR (ICLR, `ChatGLM3-6B`) | `0.349 ± 0.009` | `0.684` | `81.98` | `80.82` | `48.14` | `66.89` (`Acc3`) |
| **CH-SIMS** (`n=457`) | SentiLLM (`Qwen2.5-7B`) | `0.4238 ± 0.0095` | `0.6207` | `79.80` | `79.71` | `40.92` | `67.54` (`Acc3`) |
| **CH-SIMS** (`n=457`) | **CoMoR-OnePass v3 (`Qwen2.5-7B`)** | **`0.321 ± 0.004`** | **`0.765`** | **`84.83`** | **`85.06`** | **`53.76`** | **`73.89`** (`Acc3`) |
| **CH-SIMS v2** (`n=1,034`) | MulT | `0.291` | `0.738` | `80.68` | `80.73` | `54.81` | `73.19` (`Acc3`) |
| **CH-SIMS v2** (`n=1,034`) | MSE-Adapter (`ChatGLM3-6B`) | `0.306 ± 0.023` | `0.705` | `81.43` | `81.30` | `53.91` | `75.22` (`Acc3`) |
| **CH-SIMS v2** (`n=1,034`) | CoMoR (ICLR, `ChatGLM3-6B`) | `0.271 ± 0.010` | `0.752` | `83.88` | `83.76` | `58.38` | `77.53` (`Acc3`) |
| **CH-SIMS v2** (`n=1,034`) | MSE-Router (`Qwen2.5-7B`) | `0.2847 ± 0.0081` | `0.7277` | `82.33` | `82.15` | `58.03` | `76.47` (`Acc3`) |
| **CH-SIMS v2** (`n=1,034`) | SentiLLM (`Qwen2.5-7B`) | `0.3146 ± 0.0031` | `0.6984` | `78.92` | `79.00` | `50.19` | `72.99` (`Acc3`) |
| **CH-SIMS v2** (`n=1,034`) | **CoMoR-OnePass v3 (`Qwen2.5-7B`)** | **`0.242 ± 0.005`** | **`0.794`** | **`84.72`** | **`84.80`** | **`62.99`** | **`78.72`** (`Acc3`) |

*\*`Acc2 / F1` denotes `Non0` on MOSI, `Non0 / Has0` on MOSEI, and `Mult_acc_2 / F1_score` on CH-SIMS & CH-SIMS v2.*

---

## 3. Repository Layout & Included Result Artifacts

- `comor_v2/stage3_v3/`: Complete `CoMoR-OnePass v3` implementation (`encoder.py`, `model.py`, `training.py`, `readout.py`, `runner.py`).
- `scripts/run_s3_v3.py` & `scripts/job_s3_v3_*.slurm`: Multi-GPU POSIX-locked (`fcntl.lockf`) grouped `pilot` / `oof` / `readout` / `deploy` / `valid` / `profile` worker pipeline.
- `scripts/eval_s3_v3_test.py`: One-shot strictly read-only Official `Test` evaluator across all 4 datasets.
- `tests/test_s3_v3.py`: 12 CPU unit tests verifying zero AV->T forward leakage, zero clean-K/V backward gradient leakage, two-clock epoch recovery, 27-feature `C+U` allowlist enforcement, and `test`-split access blocking.
- `outputs_stage3_v3/`:
  - `paper_external_comparison.md`: Full publication comparison against external MSA baselines and ICLR `CoMoR`.
  - `test_summary.md` & `test_summary.json`: Complete 4-dataset Official `Test` metrics and 5,000-draw paired source-video bootstrap 95% CIs.
  - `onepass_v3/summary_valid.{md,json}` & `onepass_v3/protocol.json`: Official `Valid` summary, RTX 3090 live latency profiles (`profile.json`), SHA-256 code/corpus protocol manifest, fitted OOF routers (`readouts/fits.json`), all `fit.json` training receipts, and all OOF/Valid `.npz` prediction tables (large `.pt` weight files are excluded via `.gitignore`).
  - `test_eval/`: Per-dataset Official `Test` reports and per-seed `.npz` prediction tables (`1111, 2222, 3333`).

---

## 4. Verification & Usage

```bash
# 1. Run all 12 CPU causality, gradient-firewall, router-allowlist, and split-guard tests
CUDA_VISIBLE_DEVICES='' python -B -m unittest tests/test_s3_v3.py -v

# 2. Run train/valid worker inside a GPU allocation (strictly touches train & valid only)
python -B scripts/run_s3_v3.py --datasets mosi,sims,simsv2,mosei

# 3. Run one-shot read-only Official Test evaluation after all 4 Valid & Profile receipts are sealed
python -B scripts/eval_s3_v3_test.py --datasets mosi,mosei,sims,simsv2
```

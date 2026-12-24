# OnePass: Verifiable Single-Pass Multimodal Auditing

**Tracing How Audio and Vision Affect Multimodal Sentiment Predictions with OnePass**

This branch contains the complete implementation, frozen per-clip evaluation artifacts, CPU mechanism verifier, and table/figure replay suite for **OnePass**.

OnePass packs a clean transcript prefix and an audio-visual coalition suffix into one non-generative forward pass of a frozen 7B decoder (`Qwen2.5-7B` or `Llama-2-7b-hf`), simultaneously emitting four structurally isolated subset predictions (`{T, TA, TV, TAV}`) under a static out-of-fold simplex readout. This single-pass design separates **structural access** (which modalities can causally affect each subset score), **causal sensitivity** (exact 4-corner intervention shifts and interaction residuals), and **predictive utility** (matched out-of-sample MAE and polarity/magnitude decomposition).

## Main Results at a Glance

### 1. Structural Access & Isolation (CH-SIMS, Table 1)

Opening only the two cross-bank edges (`Audio bank -> TV cues` and `Vision bank -> TA cues`, control **OpenBank**) leaves predictive MAE and label-alignment nearly unchanged, yet breaks subset isolation and induces cross-stream sign reversals.

| Metric (CH-SIMS) | OpenBank (Cross-bank open) | **OnePass (Isolated)** |
|---|---:|---:|
| Test MAE ↓ | 0.32288 | **0.32062** |
| Modality label alignment $G$ | 0.01885 | 0.01875 |
| Max. excluded-branch shift (cross-source audio swap) | 1.09206 | **0** |
| Nominal $p_{TV}$ sign flips under audio swap | 51 / 1,356 | **0 / 1,356** |
| Fused polarity changes when restoring clean $p_{TV}$ (cross / within) | 23 / 16 of 1,356 | **0 / 0** |
| 4-corner interaction residual $R_I$ | 0.43715 | **$2.64 \times 10^{-16}$** |

### 2. Matched Predictive Utility Across Four Benchmarks & Two Backbones (Table 2B)

Seed-averaged test MAE (3 deployment seeds: `1111`, `2222`, `3333`; lower is better). `*` marks 95% source-video-grouped cluster bootstrap CIs excluding zero (5,000 draws).

| Backbone | Dataset | Text | Joint-1 | Train-2 | Read-2 | **OnePass** | Text − OP | Joint-1 − OP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B | CMU-MOSI | 0.5304 | 0.5570 | 0.5285 | **0.5272** | 0.5302 | +0.0002 | +0.0267* |
| Qwen2.5-7B | CMU-MOSEI | 0.4711 | 0.4750 | 0.4629 | 0.4619 | **0.4600** | +0.0111* | +0.0150* |
| Qwen2.5-7B | CH-SIMS | 0.3568 | 0.3489 | 0.3295 | 0.3275 | **0.3206** | +0.0362* | +0.0283* |
| Qwen2.5-7B | CH-SIMS v2 | 0.2949 | 0.2529 | 0.2507 | 0.2446 | **0.2415** | +0.0534* | +0.0114* |
| Llama-2-7B | CMU-MOSI | 0.5547 | 0.5752 | **0.5437** | 0.5441 | 0.5474 | +0.0073 | +0.0278* |
| Llama-2-7B | CH-SIMS | 0.4257 | 0.3956 | 0.4109 | 0.3862 | **0.3708** | +0.0550* | +0.0249* |

### 3. Single-Pass Efficiency & 4-Corner Interventions (Tables 3 & 4)

- **Latency (RTX 3090, 24 configurations across 4 datasets × 2 token buckets × batch sizes 1/4/8)**: `OnePass` (4 views, `1.00×`) stays near single-head `Joint-1` (`0.93×`, range `0.86–0.97×`) while outperforming `Batch4` (`1.23×`, range `1.14–2.49×`) and `SharedKV` (`2.68×`, range `1.66–3.01×`).
- **Paired AV interventions & clean-head deletion reconstruction (Table 4A)**: On MOSI ($n=685$), cross-source replacement increases MAE by `+0.00976 [0.00125, 0.01800]` whereas within-source replacement changes MAE by `-0.00005 [-0.00402, 0.00396]` (cross minus within `+0.00982 [0.00122, 0.01886]`; sign-standardized across same/opposite/neutral target-pair strata `+0.00954 [0.00068, 0.01894]`), despite substantial within-source output movement (`mean |ΔF| = 0.055`). On CH-SIMS ($n=452$), both cross-source (`+0.06992`) and within-source (`+0.06862`) incur strong degradation (cross minus within `+0.00130 [-0.01735, 0.02256]`, `mean |ΔF| = 0.176`; within-source opposite-minus-same sign gap `+0.11774 [0.06963, 0.16642]`); holding donor vision fixed still gives audio sensitivity `0.04742 [0.04232, 0.05238]` (vs `0.04483 [0.04014, 0.04949]` with recipient vision), yet deployed $TA$ contribution is identically `0` (100% via `TAV`, residual `< 1e-13`). Under availability deletion, every surviving path retains its exact clean score (`0` max shift), so applying each availability pattern's weights to OnePass's single-pass clean scores reproduces all deletion predictions and interactions (`0.15567` MOSI, `0.10601` CH-SIMS) to numerical precision; on MOSI, removing vision switches $w_{TA}$ from `0` to `1`, and even renormalizing full-input weights over surviving paths (without fallback weights) keeps MOSI deletion $|I|$ at `0.05891` (`3.4×` cross-source). In an exploratory matched-donor cross-source AV comparison (Appendix E), `OnePass-Direct` incurs `-0.00757 [-0.01383, -0.00108]` lower cost than OnePass on MOSI and `+0.01796 [0.00617, 0.02950]` higher cost on CH-SIMS.

### 4. External Model Audits (Table 4B & Appendix G, Table 12)

Applying our auditing protocol to three independently published external architectures uncovers concrete failure modes missed by aggregate MAE/accuracy reporting:

- **SentiLLM** (ACM MM 2026, released revision `9042843`, synthetic CPU probe): `MultiLayerCrossAttnBlock` computes cross-attention (max internal shift `0.445` / `0.456` with 4 / 8 heads) and returns its input query unchanged (`0.0` returned focus shift, `0/4` nonzero gradients), while replacing the ambient stream moves a scalar gate (`0.162`) that LayerNorm scale invariance suppresses to `2.77e-7` ($\epsilon = 10^{-5}$). Table 2A's local Qwen runs use this unmodified revision; `verify_sentillm.py` reproduces the live CPU probe directly.
- **MSE-Adapter** (AAAI 2025, ChatGLM3-6B, 3 seeds each on MOSI $n=685$ & CH-SIMS $n=452$): All 6 local checkpoints replicate archived clean metrics to $\le 3\times 10^{-8}$ error with `0.0%` parse failures; the prespecified sign-standardized MOSI contrast is inconclusive (`+0.00113 [-0.00070, +0.00310]`) because joint AV swaps leave `2,038/2,055` (`99.2%`) cross-source and `2,034/2,055` (`99.0%`) within-source decoded strings unchanged (`1,342/1,356` each on CH-SIMS; `mean |ΔF| ≈ 0.004`).
- **MTFN** (ACL 2020 / MMSA, CH-SIMS $n=452$, 3 seeds `1111/1112/1113`): Zeroing visual input features versus encoded vectors before tensor fusion yields opposite fused signs in **`160/1,356`** pairs (`0`, `39`, `121` by seed) and shifts visual $\Delta\text{MAE}$ by `+0.01899 [+0.00325, +0.03424]`. Across sources/within sources, MTFN externally corroborates CH-SIMS within-source utility (`+0.03571 [0.02187, 0.05104]`) and opposite-minus-same polarity gap (`+0.09290 [0.05825, 0.13132]`), while revealing seed-1111 visual collapse (`var = 0`, fused `V` ΔMAE `-0.00006`) and near-zero audio utility (`-0.00007`).

## Quick CPU Verification (~15 seconds)

This repository supports two self-contained offline CPU checks without downloading corpora or 7B checkpoints—(1) a live tiny-decoder mechanism & theorem check through the production OnePass code, and (2) an independent numerical replay from frozen per-clip predictions and timing records that verifies all 12 paper tables (including Tables 4B and 12) and regenerates the data-driven pure-vector Figure 2 (`fig2_auditing.pdf`)—plus (3) an optional live CPU verifier (`verify_sentillm.py`) that runs the SentiLLM attention probe directly against your local checkout of official revision `9042843409e165a28c2374ad0148215dd0928e74`.

Use Python 3.10 with the dependencies in `requirements.txt` (an existing compatible environment is sufficient):

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_mechanisms.py
python replay_paper.py
python replay_paper.py --figures
```

Both replay commands run the same numerical audit. Adding `--figures` regenerates the data-driven pure-vector PDF `replay_outputs/fig2_auditing.pdf` byte-identically to the manuscript figure:

- `fig2_auditing.pdf` combines a 2×2 grid of bar charts for prediction movement and MAE change (with 95% confidence intervals for MAE change) with a 7×4 annotated diverging heatmap of single-stream errors. Separate color scales cover the English and Chinese datasets. (Figure 1 in the paper is a static schematic architecture diagram with no plotted experimental numbers.)

Run with standard Python (assertions enabled). Numerical replay requires only NumPy. PDF rendering requires Matplotlib. The live decoder check uses PyTorch, Transformers, SciPy, and scikit-learn. The tested stack uses Python 3.10, PyTorch 2.0.1, Transformers 4.44.2, and NumPy 1.26.x.

- **Live check (`verify_mechanisms.py`).** Runs a four-layer, width-16 Qwen2 decoder with randomly initialized weights on nine synthetic clips, verifying the 4D attention mask difference, span-local rotary indices, `SiteRefresh` hooks, OOF calibration/simplex fitting, exact zero excluded-path shift and `< 1e-13` interaction residual for OnePass versus nonzero leakage/residual for OpenBank (`C3`), plus exact rational checks for routing, polarity locking, feature deletion, 5-way gain partitioning, and path cancellation.
- **Frozen replay (`replay_paper.py`).** Independently recomputes all 12 tables (Tables 1–12, including external audits in Tables 4B and 12) from native per-clip `.npz` scores and measured timings, asserting exact match against `artifacts/reference_numbers.json`, `artifacts/paper_cells.json`, and `artifacts/tab_interventions_main.tex`. Writes `replay_outputs/recomputed.json`.
- **Optional live SentiLLM check (`verify_sentillm.py`).** Upstream SentiLLM source files are not redistributed here. To rerun the live CPU probe directly against the published SentiLLM implementation (no GPU, LLM weights, PEFT stack, or datasets required), check out revision `9042843409e165a28c2374ad0148215dd0928e74` and run:

```bash
git clone https://github.com/especiallyW/SentiLLM.git /tmp/SentiLLM
git -C /tmp/SentiLLM checkout 9042843409e165a28c2374ad0148215dd0928e74
python verify_sentillm.py --sentillm-repo /tmp/SentiLLM
```

The verifier checks SHA-256 and Git blob SHA-1 hashes of `models/utils.py` and `models/sentillm.py` (plus `HEAD` when Git metadata is present), isolates `SCCAStateAbstraction`, executes the float64 CPU probe for 4 and 8 heads, and asserts exact parity with `artifacts/external/sentillm_check.json`.

## Repository Layout

| Path | Role |
|---|---|
| `verify_mechanisms.py` | Fast CPU live-decoder isolation test (OnePass vs OpenBank) and exact algebraic checks |
| `verify_sentillm.py` | Optional live CPU verifier for SentiLLM rev. `9042843` (`SCCAStateAbstraction` focus/ambient probe & receipt parity) |
| `replay_paper.py`, `external_replay.py`, `figures.py` | Independent CPU audit of Tables 1–12 (including 9 external records & SentiLLM probe) and vector PDF figure generator |
| `onepass_paths.py` | Environment-variable path configuration (`ONEPASS_{DATA,MODEL,OUTPUT,REPORTS}_ROOT`) |
| `comor_v2/stage3_v3/` | Core OnePass architecture (`model.py`, `encoder.py`, `training.py`, `readout.py`, `runner.py`) |
| `comor_v2/` | Shared preparation, decoder wrappers, evaluation, and protocol helpers required by imports |
| `p0v3/` | Matched architecture controls (`B1`–`B4`, `C1`–`C3`, `D1`–`D3`), OOF scoring, and latency profiler |
| `acl_p0/` | Cross-backbone (`Qwen2.5-7B` & `Llama-2-7B`) independent Text, Joint-1, Train-2, Read-2, and OnePass suite |
| `acl_suppl_zero/` | 4-corner interventions, Llama swaps, polarity-locked swaps, val-vs-OOF & $\kappa$ ablations, matched RTX 3090 profiling |
| `mca_control/`, `no_ssd_ablation/`, `acl_revision_exp/` | Direct control, SSD-off 2×2 interaction ablations, and component ablations (`NoRefresh`, `Scalar_L1`, `NoPolarity`, `NoSoftmin`, `B1_Large_NoSSD`, `B1_Direct_NoSSD`, CH-SIMS v2 controls) |
| `scripts/` | Data preparation, grouped GPU training, sealed test evaluation, and cross-source swap entry points |
| `tests/test_s3_v3.py` | Core OnePass unit/contract test suite |
| `artifacts/` | Sanitized per-clip `.npz` prediction/intervention arrays (90 archives, 975 tensors, including `artifacts/external/`), latency JSON, SentiLLM receipt, and summary CSVs |

## Paper-to-Code Map

The paper names correspond to these control IDs in `p0v3/` — `Joint-1 = B1`, `Joint-4 = B3`, `Text+3Joint = B4`, and `OpenBank = C3`. The live check in `verify_mechanisms.py` uses `C3` for OpenBank.

| Paper location | Implementation and replay entry points |
|---|---|
| §1 and §6.1, Table 1 | `p0v3/controls.py` defines OpenBank (`C3`). `acl_suppl_zero/interventions.py` collects common recipients. `replay_paper.interventions` recomputes label alignment, sign reversals, shifts, and residuals. |
| §3, Figure 1, Appendices A–B | `comor_v2/stage3_v3/model.py` packs spans and applies attention. `encoder.py` contains temporal pooling and `SiteRefresh`. `training.py`, `readout.py`, and `runner.py` implement optimization, OOF calibration, and execution. `verify_mechanisms.py` tests both propositions. |
| §§4–5, Tables 2B and 6, Appendix C | `acl_p0/{models,train,assess}.py`, `p0v3/{ensemble,scoring}.py`, and `acl_revision_exp/` provide matched systems. `replay_paper.matched` checks 30 rows and 24 contrasts. |
| Tables 3 and 10, Appendix E | `p0v3/bench.py` and `acl_suppl_zero/profile_clean.py` provide execution modes. `replay_paper.profiles` recomputes measured medians and ratios. |
| §§6.2–6.3, Table 4A, Figure 2 | `scripts/run_cross_swaps.py`, `acl_suppl_zero/{llama_swaps,interventions,locked_swaps}.py`, `replay_paper.interventions`, `components`, and `figures.py` cover replacement, zeroing, and deletion. |
| Table 5, Appendix A | `artifacts/training.csv`, `selection.csv`, and `reference_numbers.json` retain training and calibration summaries. |
| Table 7, Appendix C | `replay_paper.unseen` derives edition overlap from test IDs and the v2 training source list. |
| Table 8, Appendix D | `p0v3/`, `mca_control/` (Direct), `no_ssd_ablation/`, `acl_revision_exp/`, and `acl_suppl_zero/zero_gpu.py` implement the controls. `replay_paper.ablations` works from test scores. |
| Table 9, Appendix E | `replay_paper.audit` checks assignments, fixed weights, all ten systems, and the six active dual-path responses. |
| §6.3, Table 11, Appendix F | `replay_paper.partition` and `gains` check unrestricted gain, masking, polarity locking, rescaling, and equal averaging. |
| §6, Tables 4B & 12, Appendix G | `verify_sentillm.py` reruns the live SentiLLM CPU probe. `external_replay.py` reconstructs Table 4B and the full Table 12 external audits, including paired source intervals, sign standardization, and seed-specific checks. |

## What the Artifacts Contain

Frozen `.npz` keys and intervention paths retain the original code IDs. Use the same mapping when looking up paper results — `Joint-1 = B1`, `Joint-4 = B3`, `Text+3Joint = B4`, and `OpenBank = C3`.

`artifacts/full/{backbone}_{dataset}.npz` stores IDs, native target `y`, audio and vision presence, seeds `1111/2222/3333`, and native-scale scores in seed-by-clip order. `T` denotes independent Text, `B1` Joint-1 (single-head fusion), `A` Train-2, `B` Read-2, and `C` OnePass. `internal_T` is the within-model text score. `valid_text` and `valid_y` allow the replay to refit a separate nonnegative MAE slope per seed (clipped to `[-1, 1]` on Chinese datasets, unbounded on English datasets, checked against `rescaled`).

Qwen files also store scalar outputs for validation-only calibration (`validation`) and zero median mixing (`kappa0`). MOSI and CH-SIMS include all Table 8 controls. CH-SIMS includes modality annotations, paired heads, and a conflict mask derived from opposite nonzero signs between the human text label and either human sensor label. CH-SIMS v2 includes scores for Joint-4, Text+3Joint, and OpenBank and the training source list.

| Folder under `artifacts/` | Archives | Population |
|---|---:|---|
| `full` | 6 | All test clips for each backbone and dataset |
| `primary` | 12 | Qwen, four datasets, complete clips |
| `repeat` | 12 | Independent `AV2` donors and `AV` scores only |
| `interventions` | 33 | OnePass in four conditions on two datasets and OpenBank (`C3`) in three conditions on CH-SIMS |
| `llama` | 6 | Llama primary assignments |
| `direct` and `nossd` | 12 | Direct and OnePass without stochastic sensor dropout |

Corner arrays use columns `[T, TA, TV, TAV, fused]`. The four keys are `clean`, `A`, `V`, `AV`. `AV2` shares the primary clean baseline and supplies no single-stream corners. `ix` indexes full-test rows; `donor` indexes the local complete cohort or eligible within-source cohort. For matched comparisons, apply `paired` to recipients after assigning donors (preserving the five singleton donors in the CH-SIMS cross-source draw). Deletion uses availability codes `3, 2, 1, 0`, so the fixed-weight residual is undefined there.

For MOSI vision, the printed path means sum to `0.04631 + 0.04335 = 0.08966` (unrounded `0.08966551774692777`); the replay uses unrounded changes for the `13.9%` cancellation estimate.

A source is the prefix of the benchmark ID before `$_$`. The 5,000 bootstrap draws use NumPy's default generator with seed `20261213` and sorted unique sources: average paired errors over seeds first, resample whole videos, divide summed errors by the sampled clip count, and take the 2.5th and 97.5th percentiles.

## Full Reproduction on One GPU

Use a Linux machine with a visible BF16-capable CUDA GPU, a CUDA build of PyTorch, and sufficient storage for checkpoints, ragged features, and caches. The published latency session used an RTX 3090. Run from the repository root; all commands use local files with no scheduler or remote API required after obtaining the licensed inputs.

```bash
export CUDA_VISIBLE_DEVICES=0
export ONEPASS_DATA_ROOT="$PWD/data"
export ONEPASS_MODEL_ROOT="$PWD/models"
export ONEPASS_OUTPUT_ROOT="$PWD/runs"
export ONEPASS_REPORTS_ROOT="$PWD/reports"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Place base model snapshots (configuration, fast tokenizer, safetensors index, and all indexed shards) under `$ONEPASS_MODEL_ROOT/Qwen/Qwen2.5-7B/` and `$ONEPASS_MODEL_ROOT/Meta/Llama-2-7b-hf/`. Place the original processed MMSA feature pickles under `$ONEPASS_DATA_ROOT/` preserving official split dictionaries, clip order, transcripts, labels, lengths, and unaligned feature arrays (`scripts/prepare.py` verifies the registered SHA-256 digests in `comor_v2/stage3/protocol.py`):

| Key | Relative feature path | Audio / vision widths | Test / complete |
|---|---|---:|---:|
| `mosi` | `CMU-MOSI/Processed/unaligned_50.pkl` | 5 / 20 | 686 / 685 |
| `mosei` | `CMU-MOSEI/Processed/unaligned_50.pkl` | 74 / 35 | 4659 / 4599 |
| `sims` | `CH-SIMS/Processed/unaligned_39.pkl` | 33 / 709 | 457 / 457 |
| `simsv2` | `SIMS_V2/ch-simsv2s.pkl` | 25 / 177 | 1034 / 1034 |

### Prompts

The collator appends the following literal text after the transcript. OnePass uses `TEXT_PROMPTS` in `comor_v2/stage3/data.py` for both backbones (MOSI/MOSEI share the English template; CH-SIMS/CH-SIMS v2 share the Chinese template):

```text
Please predict the sentiment intensity of the above text in the range [-3.0, +3.0]. Assistant: The sentiment is
请对上述文本的情感强度进行预测，范围在[-1.0, 1.0]之间。响应: 情感为
```

`comor_v2/stage3/data.py` also defines `MULTIMODAL_PROMPTS` for the earlier multimodal collator:

```text
Please predict the sentiment intensity of the above multimodal content in the range [-3.0, +3.0]. Assistant: The sentiment is
请对上述多模态内容的情感强度进行预测，范围在[-1.0, 1.0]之间。响应: 情感为
```

### Command Order

1. **Core OnePass (Qwen2.5-7B across all 4 datasets, OOF calibration, sealed test, and cross-source swaps):**

```bash
set -e
python -m scripts.prepare
python -m scripts.run_s3_v3 --datasets mosi,mosei,sims,simsv2
python -m scripts.eval_s3_v3_test
python -m scripts.run_cross_swaps --seed-mode primary mosi mosei sims simsv2
python -m scripts.run_cross_swaps --seed-mode repeat mosi mosei sims simsv2
python -m p0v3.scoring
```

2. **Architecture controls (`B1`–`B4`, `C1`–`C3`, `D1`–`D3`), timing benchmarks, and matched cross-backbone (`Qwen2.5-7B` & `Llama-2-7B`) suite:**

```bash
python -m p0v3.worker
python -m p0v3.bench
python -m acl_p0.plan --seal
python -m acl_p0.assess
python -m acl_p0.worker
python -m acl_p0.report
```

3. **Direct control, SSD-off ablations, and component/v2 controls:**

```bash
python -m mca_control.worker
python -m mca_control.report
python -m no_ssd_ablation.worker
python -m no_ssd_ablation.report
python -m acl_revision_exp.worker --tracks v2_core,core_ablate,text_cap12,deep_ablate,mosei_core
python -m acl_revision_exp.report
```

4. **Calibration ablations, Llama swaps, common-recipient 4-corner interventions, polarity-locked swaps, and matched RTX 3090 profiling:**

```bash
python -m acl_suppl_zero.zero_gpu
python -m acl_suppl_zero.llama_swaps
python -m acl_suppl_zero.interventions
python -m acl_suppl_zero.locked_swaps
python -m acl_suppl_zero.profile_clean
```

## Scope and Provenance

This branch excludes raw media, transcripts, feature pickles, model weights, checkpoints, cluster job records, training logs, and full histogram tensors. Obtain each dataset and base model under its applicable license.

As noted in Appendix D of the paper, the original Direct OOF fold-4 receipts for MOSI and CH-SIMS were replaced after scoring; the saved assessment and frozen predictions support verification of the reported results, and fresh Direct runs fit all five folds with new receipts.

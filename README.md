# OnePass · Anonymous software and reproducibility bundle

**Tracing How Audio and Vision Affect Multimodal Sentiment Predictions with OnePass**

Two self-contained CPU checks exercise the OnePass decoder and replay the paper from frozen predictions and timings. A third, optional check runs the SentiLLM attention probe directly against your local copy of the published implementation. All three work offline after setup and require no training data or model checkpoints.

## Quick CPU verification

Extract the ZIP into a new directory, change to that directory and use Python 3.10 with the dependencies in `requirements.txt`. An existing compatible environment is sufficient. For a new environment on Linux, run

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_mechanisms.py
python replay_paper.py
python replay_paper.py --figures
```

The last two commands run the same numerical audit. Choose the last one to also recreate Figure 2. Use standard Python with assertions enabled. The numerical replay by itself needs only NumPy. PDF rendering also needs Matplotlib and its dependencies. The decoder check uses PyTorch, Transformers, SciPy and scikit-learn. The tested stack uses Python 3.10, PyTorch 2.0.1 and Transformers 4.44.2. Keep NumPy on the 1.26 series for this older PyTorch build. Installation and first access to a network filesystem can take longer than execution.

### Optional live SentiLLM check

Obtain the official public SentiLLM release cited in the paper at revision `9042843409e165a28c2374ad0148215dd0928e74`. The ZIP does not redistribute upstream SentiLLM files. Point the verifier at the root of your checkout or extracted source archive.

```bash
python verify_sentillm.py --sentillm-repo /path/to/SentiLLM
```

The probe runs offline on CPU in about 1–2 seconds with a warm installation. A cold PyTorch import or network filesystem can take longer. It needs no GPU, LLM weights, PEFT stack or datasets. Before loading the state block, the verifier checks both source files against the bundled hashes. It also checks the revision and committed file contents when Git metadata is available.

Expect `SentiLLM CPU PASS` with nonzero internal attention shifts, zero returned focus and state shifts, and four disconnected parameter tensors for both head counts. This tests the specified block on synthetic inputs. It does not establish invariance of the full model. The summary reports whether HEAD was verified and the largest absolute difference from the receipt. The shift tolerance is 1e-12 on the recorded PyTorch version and 1e-9 otherwise. Use `--strict-receipt` to require 1e-12 across versions. Use `--write-json probe.json` to save the new result separately or `--receipt PATH` to select a reference.

### What to check in the results

- **Live check.** A four-layer, width-16 Qwen2 decoder with randomly initialized weights runs on nine synthetic clips. The test checks the mask difference, local rotary indices and calls to SiteRefresh. Temperatures, median mixing and simplex fitting run on a separate synthetic table. A fixed interior simplex for complete clips keeps every path active in the leakage experiment. OpenBank (archived as `C3` in code) changes only the permitted bank-to-cue edges of the same network. Expect exact zeros on excluded paths, a OnePass residual below 1e-13 and a nonzero OpenBank (`C3`) residual. Exact rational examples cover routing, locking and deletion.
- **Frozen replay.** The program fails on mismatched numerical references or printed cells. It writes `replay_outputs/recomputed.json` containing checked cells, paired effects, movements and stream intervals. Cell indices in this file count the header as row zero. With `--figures`, the tested environment reproduces `replay_outputs/fig2_auditing.pdf` byte-for-byte as a pure vector PDF. It renders the paired movement and utility charts with utility intervals and the 28-cell heatmap from frozen predictions. Figure 1 is a supplied architecture schematic without experimental data and is distributed in the source ZIP. The replay also checks the four analogous MOSI within-source intervals, giving 32 in all. The extra reference comes from the original direct-index bootstrap on the same arrays.
- **Expected landmarks.** Cross-source audio replacement changes the nominal TV sign in 51 of 1,356 OpenBank (`C3`) pairs and zero OnePass pairs. The paired cross-minus-within MAE contrast is +0.00982 on MOSI and +0.00130 on CH-SIMS. These two contrasts resample the difference directly. Restoring the clean TV score after an audio swap changes 23 cross-source and 16 within-source fused signs for OpenBank (`C3`) and none for OnePass. Applying availability weights to clean heads recovers both deletion contrasts. Removing vision switches MOSI's TA weight from zero to one. The MOSI gap standardized to pooled target-sign proportions is +0.00954 [0.00068, 0.01894]. Within CH-SIMS sources, the opposite-minus-same sign gap is +0.11774 [0.06963, 0.16642].
- **MOSI deletion (§6.2).** With clean heads fixed, the deployed fallback gives mean |I| of 0.15567 (9.0× cross-source). Renormalizing the full-input weights over surviving paths gives 0.05891 (3.4×). Both ratios use the same 685 recipients.
- **Direct comparison (Appendix E).** The exploratory cross-source AV replacement cost is swap MAE minus clean MAE. With identical donors, OnePass-Direct minus OnePass is −0.00757 [−0.01383, −0.00108] on MOSI (685 clips, 31 sources) and +0.01796 [0.00617, 0.02950] on CH-SIMS (457 clips, 59 sources). This comparison includes all complete clips. On CH-SIMS the OnePass and Direct joint scores have similar mean |I| (0.10098 and 0.10150). Their joint weights (0.414 and 0.583) give fused mean |I| of 0.04183 and 0.05919, respectively.
- **Joint audio response.** With CH-SIMS donor vision fixed, within-source audio sensitivity is 0.04742 [0.04232, 0.05238] versus 0.04483 [0.04014, 0.04949] with recipient vision. The TA contribution is zero and the maximum residual against the weighted TAV response is below 1e-13 in both contexts.
- **External landmarks.** The SentiLLM CPU probe records a change inside focus attention but zero returned change for both head counts. MSE-Adapter preserves 2,038/2,055 cross-source and 2,034/2,055 within-source MOSI strings. Its primary standardized contrast is +0.00113 [−0.00070, +0.00310]. For MTFN, visual input and vector zeroing disagree on 160/1,356 signs (0, 39 and 121 by seed), with MAE difference +0.01899. Within-source joint utility is +0.03571 and the opposite-minus-same gap is +0.09290.

## Paper and code map

Paper names correspond to these archived code identifiers: `Joint-1 = B1`, `Joint-4 = B3`, `Text+3Joint = B4`, and `OpenBank = C3`.

| Paper location | Implementation and replay entry points |
|---|---|
| §1 and §6.1, Table 1 | `p0v3/controls.py` defines OpenBank (`C3`). `acl_suppl_zero/interventions.py` collects common recipients. `replay_paper.interventions` recomputes label alignment, sign reversals, shifts and residuals. |
| §3, Figure 1, Appendices A–B | `comor_v2/stage3_v3/model.py` packs spans and applies attention. `encoder.py` contains temporal pooling and SiteRefresh. `training.py`, `readout.py` and `runner.py` implement optimization, OOF calibration and execution. `verify_mechanisms.py` tests both propositions. |
| §§4–5, Tables 2B and 6, Appendix C | `acl_p0/{models,train,assess}.py`, `p0v3/{ensemble,scoring}.py` and `acl_revision_exp/` provide matched systems. `replay_paper.matched` checks 30 rows and 24 contrasts. |
| Tables 3 and 10, Appendix E | `p0v3/bench.py` and `acl_suppl_zero/profile_clean.py` provide execution modes. `replay_paper.profiles` recomputes measured medians and ratios. |
| §§6.2–6.3, Table 4A, Figure 2 | `scripts/run_cross_swaps.py`, `acl_suppl_zero/{llama_swaps,interventions,locked_swaps}.py`, `replay_paper.interventions`, `components` and `figures.py` cover replacement, zeroing and deletion. `reconstruct` checks both MOSI deletion policies. |
| Table 5, Appendix A | `artifacts/training.csv`, `selection.csv` and `reference_numbers.json` retain training and calibration summaries. |
| Table 7, Appendix C | `replay_paper.unseen` derives edition overlap from test IDs and the v2 training source list. |
| Table 8, Appendix D | `p0v3/`, `mca_control/` (Direct), `no_ssd_ablation/`, `acl_revision_exp/` and `acl_suppl_zero/zero_gpu.py` implement the controls. `replay_paper.ablations` works from test scores. |
| Table 9, Appendix E | `replay_paper.audit` checks assignments, fixed weights, all ten systems and the six active dual-path responses. `direct_reliance` pairs the full `primary` and `direct` arrays before source resampling. |
| §6.3, Table 11, Appendix F | `replay_paper.partition` and `gains` check unrestricted gain, masking, polarity locking, rescaling and equal averaging. |
| §6, Tables 4B and 12, Appendix G | `verify_sentillm.py` reruns the live CPU probe. `external_replay.py` reconstructs the three main audit rows and the complete appendix results, including paired source intervals, sign standardization and seed-specific checks. |

The `comor_v2` package name preserves internal imports. Its earlier modules supply shared preparation, decoder, optimizer and evaluation functions. Historical comparison utilities and corpus-dependent contract tests can require intermediate run files. Only the optional SentiLLM probe requires a separate source checkout or archive.

## What the artifacts contain

`artifacts/full/{backbone}_{dataset}.npz` stores IDs, native target `y`, audio and vision presence, seeds 1111/2222/3333 and native-scale scores in seed-by-clip order. T denotes independent Text, B1 Joint-1 (single-head fusion), A Train-2, B Read-2 and C OnePass. `internal_T` is the within-model text score. `valid_text` and `valid_y` let the replay refit a separate nonnegative MAE slope for each seed. The clipped control limits Chinese predictions to [-1,1]. English predictions remain unbounded in this control. The script compares these values with `rescaled`.

For OnePass, `r_S` is a linear output on English datasets and the expectation of the uncalibrated 31-bin histogram on Chinese datasets. Scalar-L1 removes histogram cross-entropy and uses a linear head, so the CH-SIMS comparison changes both the loss and the head. Joint-1 uses the packed TAV path and replays up to 32 transcript tokens. When the entire transcript fits, the retained clean-prefix adapters receive no task gradient. Direct Joint-1 omits replay and reads the clean prefix including the prompt.

Qwen files also contain scalar outputs for validation-only calibration and zero median mixing, computed before discarding the large histograms. MOSI and CH-SIMS include all Table 8 controls. CH-SIMS includes modality annotations, paired heads and a conflict mask derived from opposite nonzero signs between the human text label and either human sensor label. CH-SIMS v2 includes scores for Joint-4 (`B3`), Text+3Joint (`B4`), OpenBank (`C3`) and the training source list.

| Folder under artifacts | Archives | Population |
|---|---:|---|
| full | 6 | All test clips for each backbone and dataset |
| primary | 12 | Qwen, four datasets, complete clips |
| repeat | 12 | Independent AV2 donors and AV scores only |
| interventions | 33 | OnePass in four conditions on two datasets and OpenBank (`C3`) in three conditions on CH-SIMS |
| llama | 6 | Llama primary assignments |
| direct and nossd | 12 | OnePass-Direct and the SSD-off OnePass control |

The replay checks all 12 tables. It reads `artifacts/tab_interventions_main.tex`, the exact Table 4 fragment from the submission sources, and matches both grids to the exported cells. It verifies Panel A from OnePass arrays and Panel B from the external observations. Reported benchmarks, training schedules, parameter counts, timing records and the SentiLLM probe are recorded observations. The software verifies these inputs and recomputes derived quantities. `replay_paper.py` reads the recorded SentiLLM receipt without running external inference. To repeat the live CPU probe, run `verify_sentillm.py` against a local copy of upstream revision `9042843409e165a28c2374ad0148215dd0928e74`.

`artifacts/external/` contains nine numeric NPZs and a CPU probe receipt for SentiLLM revision 9042843. MSE-Adapter includes parsed predictions, failure masks and exact string equality masks. Generated strings and upstream repositories are excluded. MTFN stores T, A, V and fused outputs, auxiliary targets and zero-input encoder norms and active dimensions in A, V order. Clean metric targets are MAE and correlation followed for MTFN by binary accuracy and weighted F1. Full indices refer to the corresponding Qwen test order. The replay verifies donor maps before applying `matched`. The ordered MTFN seeds 1111/1112/1113 use donor seeds 1111/2222/3333. Source intervals use 5,000 draws with seed 20261213, with sign proportions recomputed per draw.

OnePass corner arrays use columns T, TA, TV, TAV, fused score. The four keys are `clean`, `A`, `V`, `AV`. AV2 shares the primary clean baseline and supplies no single-stream corners. The test uses no AV2 residual. `ix` indexes full-test rows. `donor` indexes the local complete cohort or eligible within-source cohort. For matched comparisons, apply `paired` to recipients after assigning donors. This preserves the five singleton donors in the CH-SIMS cross-source draw. Deletion uses availability codes 3, 2, 1 and 0, so the fixed-weight residual is undefined there.

For MOSI vision, the printed path means sum to 0.04631 + 0.04335 = 0.08966. The unrounded sum is 0.08966551774692777. The replay uses unrounded changes for the 13.9% cancellation estimate.

A source is the prefix of the benchmark ID before `$_$`. The 5,000 bootstrap draws use NumPy's default generator with seed 20261213 and sorted unique sources. Average the paired errors over seeds first, resample whole videos, divide summed errors by the sampled clip count, then take the 2.5th and 97.5th percentiles. Full-test MAEs use the archived deployment predictions. Intervention deltas use the matching clean inference batch. Small numerical differences between those clean scores are possible.

`reference_numbers.json` contains the sanitized numerical record. `paper_cells.json` contains printed table values for exact rounding checks. The CSVs are supporting summaries. Latencies use the per-repetition milliseconds in `profile_clean.json`. External literature numbers in Table 2A, training hours and parameter inventories are reference material. CPU replay does not retrain models or measure GPU performance.

## Full reproduction on one GPU

Use a Linux machine with a visible BF16-capable CUDA GPU and sufficient storage for checkpoints, ragged features and caches. Use a CUDA build of PyTorch. The published latency session used an RTX 3090. Hardware, software and timing variation can affect new fits and measurements. Run from the extraction root. All commands use local files. No scheduler, remote model service or authentication token is needed after obtaining the licensed inputs.

```bash
export CUDA_VISIBLE_DEVICES=0
export ONEPASS_DATA_ROOT="$PWD/data"
export ONEPASS_MODEL_ROOT="$PWD/models"
export ONEPASS_OUTPUT_ROOT="$PWD/runs"
export ONEPASS_REPORTS_ROOT="$PWD/reports"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

These paths are the defaults in `onepass_paths.py`. Use a fresh output and reports root for a new study. Keep the paths fixed while resuming. The workers use POSIX file locks, receipts and checkpoint hashes. A local run records first-read digests for inputs that lack fit receipts. Inspect any `failure.json` before continuing a failed run.

Place base model snapshots with configuration, fast tokenizer, safetensors index and all indexed shards under `Qwen/Qwen2.5-7B/` and `Meta/Llama-2-7b-hf/` in the model root. Use the original processed MMSA feature pickles under the data root. Preserve the official split dictionaries, clip order, transcripts, labels, lengths and unaligned feature arrays. The preparation step checks the registered SHA-256 values in `comor_v2/stage3/protocol.py` and builds ragged shards. Renaming a different feature release will fail that check.

| Key | Relative feature path | Audio / vision widths | Test / complete |
|---|---|---:|---:|
| mosi | CMU-MOSI/Processed/unaligned_50.pkl | 5 / 20 | 686 / 685 |
| mosei | CMU-MOSEI/Processed/unaligned_50.pkl | 74 / 35 | 4659 / 4599 |
| sims | CH-SIMS/Processed/unaligned_39.pkl | 33 / 709 | 457 / 457 |
| simsv2 | SIMS_V2/ch-simsv2s.pkl | 25 / 177 | 1034 / 1034 |

### Prompts

The collator appends the literal prompt `P_T` after the transcript to finish the clean prefix. The final two prompt-token embeddings initialize each learned multimodal cue pair. OnePass uses `TEXT_PROMPTS` in `comor_v2/stage3/data.py` for both backbones. MOSI and MOSEI share the English template. Both Chinese datasets share the Chinese template.

```text
Please predict the sentiment intensity of the above text in the range [-3.0, +3.0]. Assistant: The sentiment is
请对上述文本的情感强度进行预测，范围在[-1.0, 1.0]之间。响应: 情感为
```

The shared data module also defines `MULTIMODAL_PROMPTS` for the earlier multimodal collator.

```text
Please predict the sentiment intensity of the above multimodal content in the range [-3.0, +3.0]. Assistant: The sentiment is
请对上述多模态内容的情感强度进行预测，范围在[-1.0, 1.0]之间。响应: 情感为
```

### Command order

First run the four Qwen datasets. Five grouped outer folds supply out-of-fold (OOF) predictions. Inner held sources select text and multimodal horizons. Temperature fitting, median blending and per-availability simplex fitting use OOF predictions. The test entry point checks deployment receipts and completed validation before preparing test views. In the frozen runs R_CU selected zero dynamic weight. The release retains the cross-validation diagnostics and fixes R_CU to this static deployment rule even if a fresh fit selects differently. Its equality to the simplex is checked during inference.

```bash
set -e
python -m scripts.prepare
python -m scripts.run_s3_v3 --datasets mosi,mosei,sims,simsv2
python -m scripts.eval_s3_v3_test
python -m scripts.run_cross_swaps --seed-mode primary mosi mosei sims simsv2
python -m scripts.run_cross_swaps --seed-mode repeat mosi mosei sims simsv2
python -m p0v3.scoring
```

The two donor modes use 20261213 and 20261214. For one missing unit, use a task such as `sims,2222`. The swap script refuses to overwrite an existing unit. Continue with the original MOSI and CH-SIMS controls, validation timing groups, independent text and paired models, including Llama. The assessment command materializes the Qwen reference scores and the local assessment receipt.

```bash
python -m p0v3.worker
python -m p0v3.bench
python -m acl_p0.plan --seal
python -m acl_p0.assess
python -m acl_p0.worker
python -m acl_p0.report
```

Then run Direct, the two SSD-off cells and the additional controls. The revision worker fits every required fold, including those reused historically. The deep ablations consume the SSD-off results.

```bash
python -m mca_control.worker
python -m mca_control.report
python -m no_ssd_ablation.worker
python -m no_ssd_ablation.report
python -m acl_revision_exp.worker --tracks v2_core,core_ablate,text_cap12,deep_ablate,mosei_core
python -m acl_revision_exp.report
```

Finally run the calibration alternatives, Llama replacements, common-recipient experiments, polarity diagnostics and matched timing session. The profiler interleaves methods at batch sizes 1, 4 and 8 with three warmups and ten repetitions. The MOSEI timing controls use synthetic weights where indicated in the CSV. Report new timings with the actual device.

```bash
python -m acl_suppl_zero.zero_gpu
python -m acl_suppl_zero.llama_swaps
python -m acl_suppl_zero.interventions
python -m acl_suppl_zero.locked_swaps
python -m acl_suppl_zero.profile_clean
```

Training and inference write under the output and reports roots. The CPU replay always reads the release's frozen artifacts, preserving the review evidence when new experiments run.

## Scope and provenance

The ZIP excludes raw media, transcripts, feature pickles, model weights, checkpoints, job records, training logs and full histogram tensors. Obtain each dataset and model under its applicable access terms. The included benchmark IDs preserve alignment, source grouping and cross-edition overlap. Predictions and label arrays permit evaluation without reconstructing media.

As noted in Appendix D, the original Direct OOF fold-4 receipts for MOSI and CH-SIMS were replaced after scoring. The saved assessment and frozen predictions support verification of the reported results. Those two missing original receipts prevent independent reconstruction of the exact historical calibration lineage. New Direct runs fit all five folds and create new receipts.

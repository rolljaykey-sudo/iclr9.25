# CoMoR with frozen ChatGLM3

The same frozen BF16 ChatGLM3-6B-base diagnoses each modality and fuses the routed nonverbal tokens with unscaled ordered text. By default, all four views use one FP32 layer mixture and one 31-anchor head. The final score is the scaled expectation of the fused distribution. There is no language generation, LoRA, learned prompt, or backbone weight update.

## Stage 3C architectural controls

For train or preflight, use `--arch v2_2 --gate-mode log --router-variant full --control NAME`. Keep independent projectors, hybrid supervision, sensor dropout 0.2 and modality dropout 0. Use one control per run.

| NAME | Change to the locked model | Folder under each dataset |
|---|---|---|
| `none` (default) | Shared head and W1 conflict | `v22_log_full` |
| `independent_heads` | Three copied diagnostic MLPs, separate fused MLP, shared layer mixture | `v22_log_independent_heads` |
| `cosine_conflict` | Half cosine distance between mixed diagnostic states | `v22_log_cosine_conflict` |
| `js_conflict` | Jensen–Shannon divergence divided by ln(2) | `v22_log_js_conflict` |
| `feature_router` | Three detached 256-dimensional summaries projected to 10 features each | `v22_log_feature_router` |

The feature router uses text activations before head dropout and the same pooled sensor activations sent to the projectors. W1 is recorded only for analysis in that control. Each audit split identifies the control and conflict metric. Audit infers the control from the checkpoint (missing means `none`). An explicit `--control` on audit checks for a match.

## Round 2 paired routing experiment

Use `--arch v2_2 --gate-mode log` or `--arch v2_2 --gate-mode qr` for training and preflight. The default v2.2 mode is `log`. Both arms use the short query for all views, layers 19/26/28, a 256-wide head with hidden dropout 0.1, and the 18-parameter pairwise router. Both retain the v2.1 isolated prefix banks and modality-local RoPE. The full training split uses hybrid supervision on all views. Modality dropout must be zero. The default `--sensor-dropout 0.2` masks pooled hidden channels consistently across the four slots of each sensor.

| Mode | How gates affect fusion | Zero gate on a present sensor |
|---|---|---|
| `log` | Add the log gate to attention from transcript and query tokens to that bank | Block its outgoing evidence edges |
| `qr` | Rotate evidence tokens before the same prefix attention, with no attention bias | Use fixed null directions independent of the clip |

Use the same dataset, seed, batch sizes and router variant for each pair. The default full runs write to `outputs/<dataset>/v22_log_full/seed_<seed>/` and `outputs/<dataset>/v22_qr_full/seed_<seed>/`. Audit uses the checkpoint's mode. An explicit `--gate-mode` on audit checks that it matches.

## Tier 1.1

Training and preflight default to `--arch tier1_1`. Use `--arch tier1` for Phase I behavior. The Python constructor defaults to Tier 1 for compatibility. Audit reconstructs the architecture from the checkpoint configuration and treats a missing `arch` as Tier 1.

- Fused and text losses retain SmoothL1 with beta 0.1 plus 0.2 times HL-Gauss cross-entropy. Audio and vision diagnostics use only 0.2 times that cross-entropy. Each update divides fused loss by clip count and diagnostic loss by total present views, with a 0.3 auxiliary coefficient.
- Training independently drops each nonverbal stream with probability 0.2 (`--av-dropout`). A CPU generator seeded with the run seed plus 100003 draws a complete effective batch before splitting. Evaluation and preflight keep all streams. Holding activations fixed, the reduction is independent of microbatch partition up to floating-point rounding. Ordinary network dropout and kernel reductions can still vary across batch shapes.
- For each sensor m the router standardizes eight detached features in order, `mu_T, mu_m, abs(mu_T), U_T, U_m, C_Tm, C_AV, C_Tm*(U_T-U_m)`. Expectations use normalized anchors. The first two valid observations in one effective batch allow initialization from that batch's raw moments. Later updates use momentum 0.05. Missing coordinates contribute no observations. The standard deviation floor is 0.05. Masking and feature ablations follow standardization. Only training optimizer steps update these checkpointed buffers.
- The two independent gates are `sigmoid(b + theta @ features)`, zero for absent sensors. They start at 1/3. The base optimizer uses 0.0003 and the router uses 0.003 (`--router-lr`) on the same schedule. Weight decay is 0.01 on slopes and zero on intercepts. The matched `global` control learns only intercepts. The `uniform` control fixes both gates at 1/3 when present. The three reconstructed simplex weights serve only as diagnostics.
- The fixed training probe samples up to 256 clips with seed 20261213. Probe and validation summaries include router coefficients, entropy, gate moments and layer weights. Only unrounded validation MAE selects the checkpoint.

## Layout and inputs

- `comor_tier1/data.py` defines the four official pickle paths, label scales and languages. The entire training split supplies normalization statistics, the token RMS and the diagnostic prior. Pickle loading reads the container, but the code delays preparing the test split until the selected checkpoint has been restored.
- `backbone.py` loads the local Python classes, tokenizer and checkpoint directly. The frozen encoder's native checkpoint branch depends on training mode. Explicit non-reentrant block checkpoints keep the entire LLM in eval mode on differentiable A/V and fusion passes. Only the transformer part of the text diagnostic path runs under no-grad.
- `model.py` implements masked temporal pooling, independent projections, shared diagnosis, the detached router, directional token gates and the fused pass. A missing input can be supplied with a Boolean `presence` tensor of shape `[B,3]` in T/A/V order. The default assumes all three streams are present. An all-zero clip follows the specified effective-length rule. Missing modalities are removed using the attention mask.
- `math_utils.py` implements truncated Gaussian labels, normalized 1D Wasserstein distance and the training losses. Router variants are `full`, `no_conflict`, `no_uncertainty`, `no_cu`, `uniform`, and `global`. Feature ablations remove conflict, entropy, or both, including any affected interaction term.
- `trainer.py`, `metrics.py` and `audit.py` handle fitting, canonical scoring and fixed-checkpoint interventions.

The runtime reads the existing local datasets, model directory and Python installation. The reference metric parity test also reads the original `metricsTop.py`. Use trusted local pickle and checkpoint files only.

## CPU verification

Run these commands in the project directory.

```bash
cd /gpfs/work/cpt/jiachenhou23/CoMoR_Tier1
PYTHON_BIN=/gpfs/work/cpt/jiachenhou23/CoMoR/01_core/MSE-Router/.venv-repro/bin/python
mkdir -p .cache
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$PWD/.cache/hf"
export TMPDIR="$PWD/.cache" XDG_CACHE_HOME="$PWD/.cache"
"$PYTHON_BIN" -B -m py_compile comor_tier1/*.py scripts/run.py tests/*.py
bash -n scripts/train.slurm
bash -n scripts/preflight.slurm
"$PYTHON_BIN" -B -m unittest discover -s tests -v
```

Tests use synthetic clips and miniature models, including a random reduced-width 28-layer model loaded through the native ChatGLM3 source. No 6B checkpoint or benchmark pickle is needed for these tests. The CPU implementation computes GELU with the equivalent erf expression to avoid intermittent nonfinite native CPU gradients in PyTorch 2.0.1.

## GPU commands

Use separate Slurm jobs on a BF16-capable GPU. The scripts set their own GPU environment and working directory through Slurm. These examples use the supplied account. Partition, QoS and time can be overridden with sbatch options.

```bash
cd /gpfs/work/cpt/jiachenhou23/CoMoR_Tier1
sbatch scripts/preflight.slurm --dataset mosi --seed 1111
sbatch scripts/train.slurm --dataset mosi --arch tier1_1 --router-variant full --seed 1111
sbatch scripts/train.slurm --dataset mosi --arch tier1_1 --router-variant global --seed 1111
sbatch --partition=sat4090 --qos=sat8gpus --time=1-00:00:00 scripts/train.slurm --dataset sims --seed 1111
```

Use `mosi`, `sims`, `mosei` or `simsv2` and seeds 1111, 1113 and 1115. The preflight job checks the longest training transcripts in a microbatch. Its first step initializes Tier 1.1 moments or warms up the legacy routing MLP. It then checks gradients by trainable module, frozen weights, sensitivity of both sensors through the first RMSNorm, and in-memory checkpoint parity. It prints step time and peak allocated GPU memory. Preflight weights are discarded.

Training defaults to 4 clips per microbatch and 4 microbatches per update. To reduce memory while keeping batch 16, pass `--microbatch 2 --accum 8`. The last update is normalized by its actual sample count. AdamW uses LR 0.0003, 10% warmup, cosine decay and gradient clipping at 1. Training runs up to 25 epochs with patience 6. Ties on unrounded validation MAE keep the earlier epoch.

## Results

Logs go to `logs/%x-%j.out` and `logs/%x-%j.err`. Tier 1.1 writes to `outputs/<dataset>/tier1_1_<variant>/seed_<seed>/`. Tier 1 keeps `outputs/<dataset>/<variant>/seed_<seed>/`. Completed runs are protected unless `--overwrite` is passed. The run contains the following files.

| File | Contents |
|---|---|
| `history.json` | Training loss and validation metrics, diagnostics, routing statistics and mixture weights for every epoch |
| `best_valid_mae.pt` | Trainable state, fixed buffers, normalization statistics, epoch and configuration. Reuses the external frozen backbone |
| `predictions.csv` | Validation and test clip IDs, labels, normal predictions, diagnoses, routing features, donors and intervention predictions |
| `audit.json` | Normal scores, extreme-label MAE, diagnostic quality, token statistics and interventions on both splits |
| `result.json` | Completion marker, selection metadata and final normal metrics |

The CSV appends `g_A,g_V,r_A,r_V` to the legacy columns. Tier 1.1 shuffles and averages the actual two gates directly. Tier 1 uses the original three weights. For jointly present clips, `log_odds.R` is the fraction of centered log-odds variance projected onto the mean log-odds direction. It is null for zero variance or a zero mean vector. Each modality's `entropy_error_corr` measures Pearson correlation of entropy with absolute diagnostic error.

After selection each split has one normal evaluation and 14 intervention evaluations. The ten gate shuffles preserve presence patterns. The mean gate is computed within the evaluated split and presence pattern. The three sensor swaps share a seeded cross-video permutation based on the ID prefix before `$_$`. Swaps recompute diagnoses and gates. Deltas use intervention MAE minus normal MAE. Relative token variation is the RMS of cross-clip deviations divided by the overall RMS. Pairwise cosine excludes self-pairs. Undefined correlations or empty subset metrics are stored as JSON null.

To rerun an audit explicitly, the standalone command writes to the checkpoint's `reaudit/` subdirectory. Aggregation reads only completed and consistently configured three-seed sets. It reports sample SD and differences against the historical test-selected MAEs in `outputs/summary.md` and `outputs/summary.json`.

```bash
sbatch scripts/train.slurm audit --checkpoint outputs/mosi/tier1_1_full/seed_1111/best_valid_mae.pt
/gpfs/work/cpt/jiachenhou23/CoMoR/01_core/MSE-Router/.venv-repro/bin/python -B scripts/run.py aggregate
```

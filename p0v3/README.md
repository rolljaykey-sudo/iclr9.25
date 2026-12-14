# Controlled Ablations for CoMoR-OnePass (`p0v3`)

[Ablation overview](../outputs_p0v3/README.md) · [Findings](../outputs_p0v3/findings.md) · [Full report](../outputs_p0v3/report.md) · [Modality swaps and paired contrasts](../outputs_p0v3/evidence.md) · [Per-seed scores](../outputs_p0v3/comparisons.csv)

## Verifying the Published Artifacts

Run the standalone release checker from the repository root with Python 3.10 or newer (standard library only, no GPU, datasets, or model weights required):

```bash
python -B -m p0v3.check_release
```

`check_release` pairs all 160 control training records against the original `CoMoR-OnePass` fold splits, seeds, and two-stage epoch schedules, validates SHA-256 digests across the 20 assessment receipts and fitted readouts, and cross-checks every reported mean and bootstrap interval against [`outputs_p0v3/comparisons.csv`](../outputs_p0v3/comparisons.csv). Recomputing clip-level predictions or resampling bootstrap intervals from scratch requires the raw datasets and trained checkpoints.

## Experimental Design

Each of the ten controls (`B1`–`B4`, `C1`–`C3`, `D1`–`D3`) is trained on five source-video-grouped cross-validation folds and three deployment seeds (`1111`, `2222`, `3333`) per dataset on **CMU-MOSI** and **CH-SIMS**, matching the training horizons established by `CoMoR-OnePass`. Branch temperature scaling, score calibration, and static convex weights are refitted independently for each control on out-of-fold training predictions. Because `CoMoR-OnePass` converged to zero dynamic routing weight on both benchmarks, both the `CoMoR-OnePass` reference and all ten controls are evaluated under static simplex fusion (`v3_gain` denotes `Control MAE - CoMoR-OnePass MAE`, so positive values favor `CoMoR-OnePass`). Confidence intervals use 5,000 paired bootstrap resamples of source videos conditioned on the three deployment seeds, without multiplicity adjustment.

| Control group | Primary research question |
| --- | --- |
| `B1`, `B2`, `B3`, `B4` | How does coalition-structured branching compare against a single full-input head (`B1`), four heads on one shared representation (`B2`), four independent full-input queries (`B3`), or a clean text head paired with three full-input queries (`B4`)? |
| `C1`, `C2`, `C3` | What changes when replacing the 4D coalition mask with standard causal masking and consecutive RoPE positions (`C1`), opening causal attention within the multimodal suffix (`C2`), or allowing `TA` and `TV` queries to attend to both audio and visual banks (`C3`)? |
| `D1`, `D2`, `D3` | What changes when gradients are permitted to flow through clean text `K/V` states (`D1`, `D3`), when text supervision continues without stage-two freezing (`D1`, `D2`), or when both constraints are relaxed together (`D1`)? |

Note that `B1`–`B3` also omit dedicated clean-text supervision and vary query layout, making `C3` the most direct single-factor test of cross-modal attention isolation. The 15 post-hoc output-subset evaluations reuse the locked `CoMoR-OnePass` checkpoints and refit only the static simplex weights on training OOF predictions.

## Module Layout and Full Reproduction

- **Committed records**: [`outputs_p0v3/receipts/`](../outputs_p0v3/receipts/) stores per-epoch training histories, SHA-256 digests, fitted OOF readout weights, and test summaries; [`outputs_p0v3/efficiency/`](../outputs_p0v3/efficiency/) records raw interleaved RTX 3090 benchmark timings (omitting clip IDs and cluster job metadata). Large checkpoint weights, prepared corpora, per-example ablation `.npz` dumps, and cluster logs are excluded from git.
- **CPU contract tests**: With PyTorch and `transformers` installed, run `CUDA_VISIBLE_DEVICES='' python -B -m p0v3.contracts` to execute synthetic CPU checks covering control masking, checkpoint resumption, packed vs. unpacked equivalence, and timing hooks.
- **Historical revision note**: [`outputs_p0v3/revisions/fit_before_rng_fix.py`](../outputs_p0v3/revisions/fit_before_rng_fix.py) preserves the exact `fit.py` revision under which the first uninterrupted `C3` CMU-MOSI deployment seed ran; the subsequent update touched only diagnostic and crash-recovery branches that that run never entered.
- **Re-running on a Slurm GPU cluster**:
  1. Prepare an isolated checkout or clean `outputs_p0v3` working directory (creating `logs`, `locks`, `efficiency/mosi`, and `efficiency/sims`) with access to the `Qwen2.5-7B` weights, prepared dataset splits, and locked `CoMoR-OnePass` artifacts.
  2. Run `python -B -m p0v3.subsets` for the post-hoc 15-subset analysis, and submit `sbatch p0v3/run.slurm baseline_swaps mosi sims`, `sbatch p0v3/run.slurm bench`, and `sbatch p0v3/run.slurm fidelity` on an allocated GPU (configure site-specific Slurm partition/account flags as needed; `P0_PYTHON` overrides the Python binary).
  3. Touch empty `ensemble.ready` and `assessment.ready` sentinel files in `outputs_p0v3/`, then submit `sbatch p0v3/run.slurm` once per available GPU worker to claim and train all 160 fits via non-blocking file locks. Once complete, build and verify the markdown/CSV summaries with `python -B -m p0v3.report --verify --final`.

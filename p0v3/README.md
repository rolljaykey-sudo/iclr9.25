# CoMoR-OnePass V3 ablations on MOSI and CH-SIMS

[Findings](../outputs_p0v3/findings.md) · [Full report](../outputs_p0v3/report.md) · [Paired comparisons and interventions](../outputs_p0v3/evidence.md) · [Per-seed scores](../outputs_p0v3/comparisons.csv)

## Check the published results

Run the following from the repository root with Python 3.10 or newer. This check only uses the standard library.

```bash
python -B -m p0v3.check_release
```

The checker pairs all 160 training records with the original V3 folds, seeds and epoch budgets. It checks the source and readout digests for the 20 assessments and compares their scores and confidence intervals with the published table. It does not require the datasets or weights. Recomputing predictions or resampling intervals requires the original artifacts.

## Experimental design

Each control has five source-video-grouped out-of-fold fits and three deployment seeds (1111, 2222 and 3333) per dataset. The original V3 sets the training horizons. Calibration and static convex weights are fitted separately for each control using training-fold predictions. Both original V3 runs have zero dynamic router mixing. Positive values in the `v3_gain` column favor V3. Intervals use 5,000 paired bootstrap draws of source videos, conditional on the three seeds. These post-hoc comparisons have no multiple-testing adjustment.

| Controls | Question |
| --- | --- |
| B1, B2, B3, B4 | How do one full-input head, four heads on one representation, four independent full-input queries, and a text head plus three full-input queries compare? |
| C1, C2, C3 | What changes with a standard causal mask and positions, causal access inside the multimodal region, or cross-modal access for the TA and TV queries? |
| D1, D2, D3 | What changes when gradients can flow through text keys and values, text training continues, or the two interventions are combined? |

The B controls also differ in supervision or query layout. C3 is the closest direct test of visibility. The 15 output subsets reuse the original trained model and refit only its static weights.

## Files and reproduction requirements

- [Training and assessment records](../outputs_p0v3/receipts/) contain aggregate histories, hashes, readout weights and metrics. [Benchmark observations](../outputs_p0v3/efficiency/) omit sample identifiers and cluster job IDs. The release excludes per-example ablation outputs, training data, checkpoints, and cluster logs.
- The archived training, control, assessment and scoring code is preserved. The published launcher uses the submit directory and `P0_PYTHON` or the active Python environment. Site-specific queue management is omitted. The worker and timing entry points target only MOSI and CH-SIMS. The [original fit revision](../outputs_p0v3/revisions/fit_before_rng_fix.py) documents the first uninterrupted C3 MOSI seed. Its only change was in diagnostic and recovery paths that seed did not enter.
- With the V3 dependencies installed, run `CUDA_VISIBLE_DEVICES='' python -B -m p0v3.contracts` for synthetic CPU tests of training, checkpoint recovery, inference and timing paths.
- Full reruns require the original backbone, prepared splits, V3 checkpoints, readouts and protocol-matched code. Use a separate working copy with an empty `outputs_p0v3` directory to keep the released reports intact. Create `logs`, `locks`, `efficiency/mosi` and `efficiency/sims` there. Set the account, partition and QoS for your own Slurm installation when submitting from the repository root.
- Run `python -B -m p0v3.subsets` for the two-dataset subset analysis. The GPU modules `baseline_swaps mosi sims`, `bench` and `fidelity` run via `sbatch p0v3/run.slurm MODULE [ARGS]`. The first writes the matched cross-video permutations under `../reports/comor_v3_check_20261213/`. Use a fresh output location. Finish those steps before running the assessment workers.
- Create empty `ensemble.ready` and `assessment.ready` files in the fresh output directory. Submit `p0v3/run.slurm` once per available GPU. Workers claim independent fits with shared file locks. Each control is evaluated after its eight fits and readout are ready. Use `python -B -m p0v3.report --verify --final` on the full run, and `p0v3.check_release` on this public archive.

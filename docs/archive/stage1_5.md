# Stage 1.5 — Prompt-Terminal Screening and Out-of-Fold Utility Routing

Run all commands below from the repository root using a Python environment with PyTorch and `transformers` installed (`PYTHON=${PYTHON:-python}`). Model training, 5-fold teacher inference, router evaluation, and GPU preflight checks require an allocated GPU; recipe locking, teacher-cache merging, and summary aggregation run on CPU.

```bash
PYTHON="${PYTHON:-python}"
```

## Step A: Backbone and Head Screening

1. Run GPU preflight verification on `mosi` or `sims`:
   ```bash
   "$PYTHON" -B scripts/preflight_stage15_gpu.py --dataset mosi
   ```
   By default this checks `lora_full + hl_gauss` (override via `--mode` and `--head`), recording parameter gradients, LoRA-`B` norms, attention masks, first-layer directions, checkpoint reload parity, and natural-gate backfill error.
2. Drain the 12 screening pilots (`frozen / lora_full / lora_top8` × `scalar / hl_gauss`, seed `1111` on `mosi` and `sims`):
   ```bash
   "$PYTHON" -B scripts/stage15_stepA_worker.py --phase screen
   ```
   Multiple GPU workers can run concurrently, or target specific cells with `--dataset`, `--mode`, and `--head`.
3. Lock the winning recipe per dataset by unrounded validation MAE (ties break deterministically by the fixed mode/head enumeration order):
   ```bash
   "$PYTHON" -B scripts/stage15_stepA_worker.py --lock-recipe --dataset mosi
   "$PYTHON" -B scripts/stage15_stepA_worker.py --lock-recipe --dataset sims
   ```
4. Train the remaining deployment seeds for the locked multimodal model `G*` (`--phase confirm`) and paired text-only baseline `T*` (`--phase text`):
   ```bash
   "$PYTHON" -B scripts/stage15_stepA_worker.py --phase confirm
   "$PYTHON" -B scripts/stage15_stepA_worker.py --phase text
   ```

Per-seed artifacts under `outputs_stage15/step_a/<dataset>/<mode>/<head>/{G,T}/seed_<seed>/` store lightweight parameter checkpoints, epoch histories, completion receipts, and validation exports (`valid/g_reference.csv` includes the natural gate, the four hard modality corners `00/10/01/11`, and corner oracle utilities).

## Step B: 5-Fold Out-of-Fold Teacher and Utility Router

```bash
"$PYTHON" -B scripts/build_7b_oof_stage15.py --dataset mosi --worker
"$PYTHON" -B scripts/build_7b_oof_stage15.py --dataset mosi --merge-only
"$PYTHON" -B scripts/fit_router_stage15.py --dataset mosi --seed 1111
```

Repeat for `sims` and seeds `1111`, `2222`, and `3333`. Five workers can train folds `0..4` in parallel; each fold standardizes audio/visual features and fits `G` strictly on its training source videos for the best epoch selected by the locked pilot. Merging verifies fold coverage, video disjointness, clip IDs, and code/data SHA-256 digests before writing `outputs_stage15/cache/oof_7b_utility_<dataset>.pt` (containing normalized endpoint errors `|y - y_hat| / s`, Shapley gains, MAD temperatures, soft targets, and sample weights).

Each router seed reuses its matched frozen `G*`: `G_cal` solves the analytic weighted-BCE constant gate, while `P` and `C` fit a `10 -> 16 -> 1` FP32 MLP (`100` full-batch AdamW steps, learning rate `1e-3`, zero weight decay) on Stage 1 OOF diagnostics and 7B OOF utilities without running 7B forwards inside the BCE loop (an optional `--joint-loss-weight 0.1` control adds one frozen-`G*` task-loss micro-batch per step under `joint_0.1/`). Validation and test exports include normal routing, train-mean gate, `G_cal`, and 20 modality-stratified gate shuffles with donor IDs and source-video bootstrap confidence intervals.

## Test-Split Evaluation and Aggregation

```bash
"$PYTHON" -B scripts/stage15_stepA_worker.py --dataset mosi --unlock-test --variant G
"$PYTHON" -B scripts/stage15_stepA_worker.py --dataset mosi --unlock-test --variant T
"$PYTHON" -B scripts/fit_router_stage15.py --dataset mosi --seed 1111 --unlock-test
"$PYTHON" -B scripts/aggregate_stage15.py
```

Test evaluation unlocks per dataset only after all three matched `G*` seeds and all `3 seeds × 3 routers` validation records are sealed. Aggregation writes `outputs_stage15/stage15_summary.{json,md}`.

## Task Claims and Regression Tests

`scripts/job_stage15_worker.slurm` provides a single-GPU Slurm worker template accepting `PHASE=preflight|screen|confirm|text|teacher|router`, `DATASET=mosi|sims`, and `SEED`. Work items are claimed exclusively via `O_CREAT | O_EXCL` under `outputs_stage15/` while treating Stage 1's `outputs/cache/oof_cache_{mosi,sims}.pt` as read-only inputs. Run the CPU test suite via:

```bash
CUDA_VISIBLE_DEVICES='' "$PYTHON" -B -m unittest discover -s tests -v
```

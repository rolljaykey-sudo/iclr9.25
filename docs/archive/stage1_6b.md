# Stage 1.6B — Single-Pass Causal Dual-Readout Prototype

Stage 1.6B shares a single causal `Qwen2.5-7B` forward pass and one full-layer `Q/V` LoRA adapter between a prefix text readout and a suffix multimodal readout. Input sequences pack `[BOS, transcript, text_prompt, modality_wrapper + 8 A/V slots, multimodal_prompt]`: the text head reads from the end of the first prompt, and the multimodal head reads from the end of the second prompt. Missing sensors are masked in attention, while dropped modalities during training interpolate a visible `Null` embedding.

CMU-MOSI uses scalar regression heads and CH-SIMS uses distributional HL-Gauss heads under the balanced joint loss `0.5 L_t + 0.5 L_m` (with an optional `0.2` normalized visual SmoothL1 auxiliary control). GPU preflight checks verify prefix causal invariance to audio-visual perturbations, suffix multimodal sensitivity, parameter gradients, and checkpoint reload parity.

## Workflow and Entry Points

Run the CPU regression suite (which executes in a temporary checkout and verifies the Stage 1.6A archive fingerprint):

```bash
PYTHON="${PYTHON:-python}"
"$PYTHON" -B scripts/test_s16b.py
```

On an allocated GPU, run preflight checks and pilot screening (`--all-aux` queues both `aux = 0` and `aux = 0.2` on seed `1111`):

```bash
"$PYTHON" -B scripts/preflight_s16b.py --dataset mosi
"$PYTHON" -B scripts/worker_s16b.py --phase pilot --all-aux
```

After inspecting validation pilot metrics (per-head MAE/F1/Corr, branch error complementarity, and single-pass latency), lock one configuration per dataset and drain the 5-fold OOF and 3-seed deployment queue:

```bash
"$PYTHON" -B scripts/lock_s16b.py --dataset mosi --aux-vision-weight 0
"$PYTHON" -B scripts/lock_s16b.py --dataset sims --aux-vision-weight 0
"$PYTHON" -B scripts/worker_s16b.py --phase full
```

In `full` mode, outer fold `k` selects its early-stopping epoch on inner fold `(k + 1) mod 5` by mean native-scale MAE across the two heads, then retrains once on all four non-held-out training folds under the 20-epoch learning-rate schedule (`10` fits per dataset). Deployment reuses the locked seed-`1111` checkpoint and trains seeds `2222` and `3333`.

## Cross-Validated Routing and Test Evaluation

In normalized score units, the calibrated multimodal prediction is `m_tilde = b_0 + (1 + a) m + beta I_V (mu_V - mean_V)`, mixed with the text anchor via `t + g (m_tilde - t)` using a standardized sigmoid gate `g` evaluated across feature tiers `S_static` (`0d`), `E_score` (`6d`), `V_corrob` (`12d`), `P_pred` (`18d`), `P_cap` (`20d`), and `C_pred` (`20d`). Visual calibration, feature standardization, and `L2` regularization are cross-validated across the five source-video folds before refitting on full training OOF predictions.

All artifacts and `O_CREAT | O_EXCL` worker claims live under `outputs_stage16b/<protocol>/`. Once validation summaries, latency profiles, and ancestor SHA-256 receipts are verified for both datasets, held-out test evaluation is unlocked explicitly via:

```bash
"$PYTHON" -B scripts/eval_s16b.py --protocol "$PROTOCOL" --unlock-test
"$PYTHON" -B scripts/aggregate_s16b.py --protocol "$PROTOCOL" --unlock-test
```

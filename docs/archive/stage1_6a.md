# Stage 1.6A — Prediction-Space Out-of-Fold Routing

Stage 1.6A fits three prediction-space routing families (`dual_7b`, `text_pair`, and `single_7b`) on a unified source-video-grouped training OOF table across **CMU-MOSI** and **CH-SIMS**. All expert parameters, feature centers/scales, and convex gates are determined on the training split, paired across deployment seeds `1111`, `2222`, and `3333`, and written beneath a content-addressed protocol directory `outputs_stage16/<SHA256>/`.

## Entry Points

Run the isolated CPU regression suite from the repository root (`scripts/test_stage16.py` stages code and lightweight probe fixtures in a temporary checkout and logs to `outputs_stage16/.runtime/unittest.log`):

```bash
PYTHON="${PYTHON:-python}"
"$PYTHON" -B scripts/test_stage16.py
```

Inside a GPU allocation, workers claim tasks from the validation DAG via:

```bash
"$PYTHON" -B scripts/stage16_worker.py
```

Individual pipeline stages can also be invoked directly (`--protocol <SHA256>` pins an existing protocol hash):

| Script | Role |
| --- | --- |
| `build_oof_stage16.py --dataset mosi` | 5 inner-fold epoch selections, 10 outer-fold refits (`T1`, `T2`), ID alignment, and OOF merge (`--role inner/T1/T2 --fold 0..4` or `--role merge`) |
| `fit_routes_stage16.py --dataset mosi` | CPU convex optimization across all routing families, exporting gate weights, train-mean controls, and optimality certificates |
| `eval_routes_stage16.py --dataset mosi --seed 1111` | Validation evaluation exporting natural predictions, donor-swap interventions, and paired metrics |
| `profile_stage16.py --dataset mosi` | Single-GPU latency, peak memory, token length, and parameter profiling on matched validation clips |
| `aggregate_stage16.py` | Cross-dataset verification of validation and cost matrices, writing `summary.{json,md}` |

Once validation and profiling receipts are complete, held-out test evaluation is run explicitly with the locked protocol hash:

```bash
"$PYTHON" -B scripts/eval_routes_stage16.py --protocol "$PROTOCOL" --unlock-test
"$PYTHON" -B scripts/aggregate_stage16.py --protocol "$PROTOCOL" --unlock-test
```

## Nested OOF Experts and Routing Families

Using the 5 source-video folds from the lightweight probe, outer fold `k` selects its early-stopping epoch `e_k` for `T1` on inner fold `(k + 1) mod 5` using the remaining three folds, then retrains `T1` (seed `2026 + k`) and `T2` (seed `12026 + k`) from the pretrained base across all four non-held-out folds for `e_k` epochs under the 20-epoch schedule. Multimodal `G` OOF predictions reuse the Stage 1.5 5-fold teacher. At deployment, `T1` and `G` share the deployment seed while `T2` rotates `(1111 -> 2222 -> 3333 -> 1111)`.

All expert scores are normalized (`y / s`). Denoting segment endpoints by `L` and `H`, linear gates take the form `g = b + theta^T x` subject to `||theta||_1 <= min(b, 1 - b)` for bounded coordinates `x in [-1, 1]`:

- **`dual_7b`** (`L = T1`, `H = G`): Outputs `L + g (H - L)`, plus a sign-protected track on CMU-MOSI that enforces a lower mixing bound `ell = (|L| + 0.1 |G|) / (|L| + |G|)` whenever `L` and `G` straddle zero (`0` when `G == 0`).
- **`text_pair`** (`L = T1`, `H = T2`): Equal-backbone two-text control comparing `Text_only` gates against `C_pred` gates conditioned on lightweight audio/visual probe diagnostics.
- **`single_7b`**: Fits `b_0 + (1 + a) G + (2 g - 1) r`, where `r` is the centered visual probe residual (`0` when vision is absent), via regularized SmoothL1 (`beta = 0.1`) with SLSQP feasibility and Huber dual certificates.

Feature tiers `S_static`, `E_score`, `P_pred`, `P_cap`, and `C_pred` span `0 / 6 / 18 / 20 / 20` dimensions, fitted via sparse HiGHS linear programs (for two-expert MAE) with secondary `L1`-norm minimization within `1e-9` of optimal objective value. Evaluation includes 20 modality-stratified gate permutations and 5 raw variable-length audio-visual donor stream swaps, summarized with 5,000-draw source-video-clustered paired bootstrap intervals.

## Output Layout (`outputs_stage16/<SHA256>/`)

| Path | Description |
| --- | --- |
| `oof/<dataset>/{inner,T1,T2}/fold_k/` | Fold checkpoints, training histories, and held-out fold predictions |
| `oof/<dataset>/experts_train.pt` | ID-aligned normalized OOF expert and diagnostic table |
| `fits/<dataset>/<family>/<track>/<variant>/fit.json` | Fitted gate weights, fold statistics, and solver optimality certificates |
| `evaluation/<dataset>/seed_<seed>/<split>/` | Base predictions, `donor_g.csv`, cell predictions, and permutation records |
| `costs/<dataset>.json` | Device metadata, batch-1/4 throughput, and latency breakdown |
| `summary{,_test}.{json,md}` | Validation and unlocked test summaries |

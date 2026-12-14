# Archived Developmental Stages

Prior to **`CoMoR-OnePass v3`** (`comor_v2/stage3_v3/`), the codebase progressed through several intermediate routing and single-pass decoder formulations. Their source modules and CPU unit tests are retained under `comor_v2/`, `scripts/`, and `tests/` both to support direct cross-version comparisons (such as `Stage 2 Dual-7B`, `Stage 3_mid`, `Combo 1`, and `Combo 2` in [`../../outputs_stage3_v3/test_summary.md`](../../outputs_stage3_v3/test_summary.md)) and to preserve SHA-256 protocol manifests across shared data and evaluation utilities.

## Contents

| Note | Scope | Corresponding Code |
| --- | --- | --- |
| [stage1_5.md](stage1_5.md) | Prompt-terminal 7B global-gate screening (`Step A`) and 5-fold out-of-fold utility routing (`Step B`) on CMU-MOSI and CH-SIMS | `comor_v2/stage15_*.py`, `scripts/*stage15*.py` |
| [stage1_6a.md](stage1_6a.md) | Prediction-space convex routing across nested out-of-fold text and multimodal experts (`dual_7b`, `text_pair`, `single_7b`) | `comor_v2/stage16_*.py`, `scripts/*stage16*.py` |
| [stage1_6b.md](stage1_6b.md) | Single-pass causal prefix/suffix dual-readout prototype sharing one `Qwen2.5-7B` forward pass and full-stack `Q/V` LoRA | `comor_v2/stage16b/`, `scripts/*_s16b.py` |

Subsequent iterations in `comor_v2/stage2/` (`2×7B` independent text and multimodal experts), `comor_v2/stage3_mid/` (mid-layer blocks `14..17` audio-visual injection), and `comor_v2/stage3_pure/` (two-coalition single-pass prototypes) directly informed the four-coalition block-masked design of `CoMoR-OnePass v3`.

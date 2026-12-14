# CoMoR-OnePass v3 vs. External Baselines & CoMoR (ICLR Version) — Official Test Set Full Metrics

## Data Sources & Protocol Audit
- **MSE-Router and SentiLLM (Qwen2.5-7B)** use three seeds and validation MAE selection. The tables below use unaligned inputs. See the [baseline records](qwen25_7b_baselines/README.md) for the separate aligned MOSI run, per-seed metrics and preprocessing details.
- **Traditional & Transformer MSA Baselines (`TFN`, `LMF`, `MFN`, `MulT`, `MISA`, `Self-MM`, `TETFN`, `CENET`, `MLF-DNN`, `MTFN`, `MLMF`, `ALMT`, `CICA`)**: From official MMSA benchmark records (`/gpfs/work/cpt/jiachenhou23/datasets/MSA/MMSA/results/result-stat.md` and verified local reproductions under `/gpfs/work/cpt/jiachenhou23/datasets/MSA/`).
- **LLM Pseudo-Token Baselines (`MSE-Adapter` on `ChatGLM3-6B` / `Llama-2-7B` / `Qwen-1.8B`) & `CoMoR (ICLR Version, ChatGLM3-6B)`**: Verified directly from `/gpfs/work/cpt/jiachenhou23/reports/comor_adapter_mean_std_20260922.{md,json}` and underlying per-seed `result.json` / `stage1_history.json` records (`mean ± sample SD`, `ddof=1`). Note that `CoMoR (ICLR)` used multi-pass LLM generation + 40-epoch best-test-MAE selection, whereas `CoMoR-OnePass v3` uses **strict validation-only (`train/valid`) selection** and **a single non-generative forward pass**.
- **`CoMoR-OnePass v3` (Ours, `Qwen2.5-7B`, 1-Pass)**: From sealed `/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage3_v3/test_summary.json` (3 deployment seeds `1111, 2222, 3333`, zero test tuning).

---

## 1. CMU-MOSI Official Test (`n = 686`, Unaligned)

| Category | Model | `MAE` ↓ | `Corr` ↑ | `Non0 Acc2` (%) ↑ | `Non0 F1` (%) ↑ | `Has0 Acc2` (%) ↑ | `Has0 F1` (%) ↑ | `Acc5` (%) ↑ | `Acc7` (%) ↑ |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Non-LLM | TFN | `0.947` | `0.673` | `79.08` | `79.11` | `77.99` | `77.95` | `39.39` | `34.46` |
| Non-LLM | LMF | `0.950` | `0.651` | `79.18` | `79.15` | `77.90` | `77.80` | `38.13` | `33.82` |
| Non-LLM | MulT | `0.880` | `0.702` | `80.98` | `80.95` | `79.71` | `79.63` | `42.68` | `36.91` |
| Non-LLM | MISA | `0.777` | `0.778` | `83.54` | `83.58` | `81.84` | `81.82` | `47.08` | `41.37` |
| Non-LLM | CENET | `0.725` | `0.795` | `85.21` | `85.22` | `83.53` | `83.49` | `50.87` | `44.90` |
| Non-LLM | TETFN | `0.708` | `0.798` | `85.37` | `85.33` | `83.24` | `83.13` | `53.64` | `45.77` |
| Non-LLM | Self-MM | `0.708` | `0.796` | `85.46` | `85.43` | `83.44` | `83.36` | `53.47` | `46.67` |
| LLM Adapter | MSE-Adapter (`ChatGLM3-6B`) | `0.672 ± 0.012` | `0.834 ± 0.010` | `88.38 ± 1.68` | `88.30 ± 1.78` | `87.08 ± 0.35` | `87.06 ± 0.38` | `55.66 ± 1.94` | `46.38 ± 1.58` |
| LLM Multi-Pass | **CoMoR (ICLR版, `ChatGLM3-6B`)** | `0.581 ± 0.013` | `0.864 ± 0.003` | `89.28 ± 0.32` | `89.21 ± 0.34` | **`88.34 ± 0.29`** | **`88.32 ± 0.27`** | `59.96 ± 0.97` | `52.43 ± 0.74` |
| LLM baseline | MSE-Router (`Qwen2.5-7B`) | `0.5613 ± 0.0088` | `0.8749 ± 0.0008` | `87.55 ± 0.69` | `87.39 ± 0.75` | `88.00 ± 0.68` | `88.00 ± 0.65` | **`61.13 ± 1.06`** | **`52.97 ± 1.32`** |
| LLM baseline | SentiLLM (`Qwen2.5-7B`) | `0.5852 ± 0.0171` | `0.8747 ± 0.0046` | **`89.68 ± 0.72`** | **`89.69 ± 0.69`** | `87.46 ± 0.81` | `87.43 ± 0.78` | `57.92 ± 0.80` | `49.27 ± 0.67` |
| **LLM One-Pass** | **CoMoR-OnePass v3 (Ours, `Qwen2.5-7B`)** | **`0.530 ± 0.005`** (`0.5302`) | **`0.894`** (`0.8939`) | `89.63` | `89.65` | `87.71` | `87.68` | `60.98` | `52.19` |
| *Gain vs. ICLR* | *`OnePass v3` over `CoMoR (ICLR)`* | **`-0.0508`** | **`+0.0301`** | **`+0.35`** | **`+0.44`** | `-0.63` | `-0.64` | **`+1.02`** | `-0.24` |
| *Gain vs. Adapter* | *`OnePass v3` over `MSE-Adapter`* | **`-0.1422`** | **`+0.0596`** | **`+1.25`** | **`+1.35`** | **`+0.63`** | **`+0.62`** | **`+5.32`** | **`+5.81`** |

---

## 2. CMU-MOSEI Official Test (`n = 4,659`, Unaligned)

| Category | Model | `MAE` ↓ | `Corr` ↑ | `Non0 Acc2` (%) ↑ | `Non0 F1` (%) ↑ | `Has0 Acc2` (%) ↑ | `Has0 F1` (%) ↑ | `Acc5` (%) ↑ | `Acc7` (%) ↑ |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Non-LLM | TFN | `0.573` | `0.714` | `81.89` | `81.74` | `78.50` | `78.96` | `53.10` | `51.60` |
| Non-LLM | LMF | `0.576` | `0.717` | `83.48` | `83.36` | `80.54` | `80.94` | `52.99` | `51.59` |
| Non-LLM | MulT | `0.559` | `0.733` | `84.63` | `84.52` | `81.15` | `81.56` | `54.18` | `52.84` |
| Non-LLM | MISA | `0.558` | `0.752` | `84.67` | `84.66` | `80.67` | `81.12` | `53.63` | `52.05` |
| Non-LLM | CICA (repro) | `0.557` | `0.744` | `84.20` | `84.16` | `80.58` | `81.07` | `53.50` | `52.21` |
| Non-LLM | ALMT (repro) | `0.541` | `0.768` | `84.72` | `84.76` | `79.17` | `79.91` | `54.75` | `53.02` |
| Non-LLM | TETFN | `0.537` | `0.770` | `86.21` | `86.11` | `84.12` | `84.35` | `55.78` | `53.90` |
| Non-LLM | Self-MM | `0.531` | `0.765` | `85.15` | `84.90` | `83.76` | `83.82` | `55.53` | `53.87` |
| Non-LLM | CENET | `0.526` | `0.778` | `86.38` | `86.32` | `83.52` | `83.85` | `56.15` | `54.26` |
| LLM Adapter | MSE-Adapter (`Qwen-1.8B`) | `0.563 ± 0.035` | `0.721 ± 0.038` | `73.09 ± 2.84`* | `73.35 ± 2.90`* | `84.03 ± 1.33` | `83.55 ± 1.42` | `53.81 ± 2.01` | `52.00 ± 1.85` |
| LLM Adapter | MSE-Adapter (`ChatGLM3-6B`) | `0.516 ± 0.018` | `0.786 ± 0.020` | `74.80 ± 3.30`* | `75.01 ± 3.44`* | `86.61 ± 0.63` | `86.31 ± 0.91` | `56.89 ± 1.06` | `54.81 ± 1.13` |
| LLM Adapter | MSE-Adapter (`Llama-2-7B`) | `0.507 ± 0.005` | `0.787 ± 0.004` | `74.74 ± 0.96`* | `74.98 ± 1.00`* | `86.74 ± 0.29` | `86.51 ± 0.32` | `57.69 ± 0.65` | `55.57 ± 0.54` |
| LLM Multi-Pass | **CoMoR (ICLR版, `ChatGLM3-6B`)** | `0.493 ± 0.003` | `0.796 ± 0.003` | `75.08 ± 2.12`* | `75.33 ± 2.21`* | **`86.88 ± 0.56`** | **`86.72 ± 0.43`** | `57.78 ± 0.21` | `55.92 ± 0.23` |
| LLM baseline | SentiLLM (`Qwen2.5-7B`) | `0.4974 ± 0.0034` | `0.8094 ± 0.0025` | `87.50 ± 0.59` | `87.50 ± 0.60` | `82.81 ± 0.87` | `83.32 ± 0.75` | `57.59 ± 0.54` | `55.76 ± 0.67` |
| **LLM One-Pass** | **CoMoR-OnePass v3 (Ours, `Qwen2.5-7B`)** | **`0.460 ± 0.0004`** (`0.4600`) | **`0.838`** (`0.8377`) | **`89.16`** | **`89.12`** | `85.66` | `85.97` | **`59.87`** | **`57.84`** |
| *Gain vs. ICLR* | *`OnePass v3` over `CoMoR (ICLR)`* | **`-0.0332`** | **`+0.0416`** | **`+14.08`** | **`+13.79`** | `-1.22` | `-0.75` | **`+2.09`** | **`+1.92`** |
| *Gain vs. Adapter* | *`OnePass v3` over `MSE-Adapter (GLM3)`* | **`-0.0562`** | **`+0.0515`** | **`+14.36`** | **`+14.11`** | `-0.95` | `-0.34` | **`+2.98`** | **`+3.03`** |

*\*Note on MOSEI generative `Non0`: `MSE-Adapter` and `CoMoR (ICLR)` decode text strings (frequently `"0.0"` on weak clips); under MMSA's strict `Non0` threshold `pred > 0`, exact `0.0` strings are classified as negative (whilst `Has0` uses `pred >= 0`), whereas `CoMoR-OnePass v3`'s continuous distributional readout eliminates discrete `"0.0"` quantization collapse.*

---

## 3. CH-SIMS Official Test (`n = 457`, Unaligned)

| Category | Model | `MAE` ↓ | `Corr` ↑ | `Acc2` (%) ↑ | `F1` (%) ↑ | `Acc3` (%) ↑ | `Acc5` (%) ↑ |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Non-LLM | MulT | `0.453` | `0.564` | `78.56` | `79.66` | `64.77` | `37.94` |
| Non-LLM | LMF | `0.441` | `0.576` | `77.77` | `77.88` | `64.68` | `40.53` |
| Non-LLM | TFN | `0.432` | `0.591` | `78.38` | `78.62` | `65.12` | `39.30` |
| Non-LLM | Self-MM | `0.425` | `0.595` | `80.04` | `80.44` | `65.47` | `41.53` |
| Non-LLM | TETFN | `0.420` | `0.577` | `81.18` | `80.24` | `63.24` | `41.79` |
| Non-LLM | MLMF | `0.409` | `0.639` | `79.34` | `79.07` | `68.36` | `41.05` |
| Non-LLM | MLF-DNN | `0.396` | `0.665` | `80.44` | `80.28` | `69.37` | `40.22` |
| Non-LLM | MTFN | `0.395` | `0.666` | `81.09` | `81.01` | `68.80` | `40.31` |
| LLM Adapter | MSE-Adapter (`ChatGLM3-6B`) | `0.395 ± 0.022` | `0.626 ± 0.027` | `79.47 ± 2.37` | `77.39 ± 3.48` | `62.80 ± 3.69` | `41.62 ± 2.34` |
| LLM Multi-Pass | **CoMoR (ICLR版, `ChatGLM3-6B`)** | `0.349 ± 0.009` | `0.684 ± 0.012` | `81.98 ± 1.76` | `80.82 ± 2.30` | `66.89 ± 2.85` | `48.14 ± 3.80` |
| LLM baseline | SentiLLM (`Qwen2.5-7B`) | `0.4238 ± 0.0095` | `0.6207 ± 0.0201` | `79.80 ± 0.88` | `79.71 ± 0.86` | `67.54 ± 0.88` | `40.92 ± 0.95` |
| **LLM One-Pass** | **CoMoR-OnePass v3 (Ours, `Qwen2.5-7B`)** | **`0.321 ± 0.004`** (`0.3206`) | **`0.765`** (`0.7653`) | **`84.83`** | **`85.06`** | **`73.89`** | **`53.76`** |
| *Gain vs. ICLR* | *`OnePass v3` over `CoMoR (ICLR)`* | **`-0.0286`** | **`+0.0810`** | **`+2.85`** | **`+4.24`** | **`+7.00`** | **`+5.62`** |
| *Gain vs. Adapter* | *`OnePass v3` over `MSE-Adapter`* | **`-0.0740`** | **`+0.1398`** | **`+5.36`** | **`+7.67`** | **`+11.09`** | **`+12.14`** |

---

## 4. CH-SIMS v2 Official Test (`n = 1,034`, Unaligned)

| Category | Model | `MAE` ↓ | `Corr` ↑ | `Acc2` (%) ↑ | `F1` (%) ↑ | `Acc3` (%) ↑ | `Acc5` (%) ↑ |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Non-LLM | Self-MM | `0.311` | `0.695` | `79.69` | `79.76` | `72.61` | `52.77` |
| Non-LLM | TETFN | `0.310` | `0.695` | `79.73` | `79.81` | `73.65` | `54.47` |
| Non-LLM | CENET | `0.310` | `0.699` | `79.56` | `79.63` | `73.10` | `53.04` |
| Non-LLM | TFN | `0.303` | `0.707` | `80.14` | `80.14` | `72.21` | `52.55` |
| Non-LLM | MFN | `0.295` | `0.727` | `81.14` | `81.19` | `73.66` | `54.53` |
| Non-LLM | MTFN | `0.293` | `0.720` | `80.43` | `80.50` | `73.71` | `56.05` |
| Non-LLM | MulT | `0.291` | `0.738` | `80.68` | `80.73` | `73.19` | `54.81` |
| LLM Adapter | MSE-Adapter (`ChatGLM3-6B`) | `0.306 ± 0.023` | `0.705 ± 0.032` | `81.43 ± 2.15` | `81.30 ± 2.19` | `75.22 ± 2.84` | `53.91 ± 3.14` |
| LLM Multi-Pass | **CoMoR (ICLR版, `ChatGLM3-6B`)** | `0.271 ± 0.010` | `0.752 ± 0.017` | `83.88 ± 0.49` | `83.76 ± 0.47` | `77.53 ± 0.62` | `58.38 ± 0.11` |
| LLM baseline | MSE-Router (`Qwen2.5-7B`) | `0.2847 ± 0.0081` | `0.7277 ± 0.0092` | `82.33 ± 0.46` | `82.15 ± 0.58` | `76.47 ± 0.90` | `58.03 ± 1.31` |
| LLM baseline | SentiLLM (`Qwen2.5-7B`) | `0.3146 ± 0.0031` | `0.6984 ± 0.0058` | `78.92 ± 1.05` | `79.00 ± 1.03` | `72.99 ± 0.50` | `50.19 ± 0.35` |
| **LLM One-Pass** | **CoMoR-OnePass v3 (Ours, `Qwen2.5-7B`)** | **`0.242 ± 0.005`** (`0.2415`) | **`0.794`** (`0.7941`) | **`84.72`** | **`84.80`** | **`78.72`** | **`62.99`** |
| *Gain vs. ICLR* | *`OnePass v3` over `CoMoR (ICLR)`* | **`-0.0297`** | **`+0.0424`** | **`+0.84`** | **`+1.04`** | **`+1.19`** | **`+4.61`** |
| *Gain vs. Adapter* | *`OnePass v3` over `MSE-Adapter`* | **`-0.0641`** | **`+0.0890`** | **`+3.29`** | **`+3.50`** | **`+3.50`** | **`+9.08`** |

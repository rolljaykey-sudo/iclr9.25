#!/bin/bash
#SBATCH --job-name=comor-s16b
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --chdir=/gpfs/work/cpt/jiachenhou23/CoMoR_v2
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage16b/logs/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage16b/logs/%x-%j.err

set -euo pipefail
py=/gpfs/work/cpt/jiachenhou23/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
args=()
if [[ -n "${DATASET:-}" ]]; then args+=(--dataset "$DATASET"); fi
if [[ -n "${PROTOCOL:-}" ]]; then args+=(--protocol "$PROTOCOL"); fi
if [[ -n "${AUX_VISION_WEIGHT:-}" ]]; then args+=(--aux-vision-weight "$AUX_VISION_WEIGHT"); fi
if [[ "${ALL_AUX:-0}" == "1" ]]; then args+=(--all-aux); fi
case "${PHASE:-pilot}" in
  preflight) exec "$py" -B scripts/preflight_s16b.py "${args[@]}" ;;
  pilot|full) exec "$py" -B scripts/worker_s16b.py --phase "${PHASE:-pilot}" "${args[@]}" ;;
  *) echo 'PHASE must be preflight, pilot or full' >&2; exit 2 ;;
esac

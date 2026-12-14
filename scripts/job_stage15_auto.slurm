#!/bin/bash
#SBATCH --job-name=s15-auto
#SBATCH --partition=gpu3090
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=20G
#SBATCH --time=03:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=outputs_stage15/logs/%x-%j.out
#SBATCH --error=outputs_stage15/logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
py="${PYTHON:-python}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

args=()
if [[ -n "${DATASET:-}" ]]; then
  args+=(--dataset "$DATASET")
fi
exec "$py" -B scripts/stage15_auto_worker.py "${args[@]}"

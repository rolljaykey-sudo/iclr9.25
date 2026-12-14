#!/bin/bash
#SBATCH --job-name=comor-v2
#SBATCH --partition=gpu3090
#SBATCH --qos=8gpus
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=outputs/logs/%x-%j.out
#SBATCH --error=outputs/logs/%x-%j.err

set -euo pipefail
: "${DATASET:?set DATASET to mosi or sims}" "${VARIANT:?set VARIANT}" "${SEED:?set SEED}" "${BACKBONE_MODE:?set BACKBONE_MODE to lora or frozen}"
project="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
interpreter="${PYTHON:-python}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$project"
exec "$interpreter" -B scripts/run_stage1.py --dataset "$DATASET" --variant "$VARIANT" --seed "$SEED" --backbone-mode "$BACKBONE_MODE"

#!/bin/bash
#SBATCH --job-name=comor-v2-s1w
#SBATCH --partition=gpu3090
#SBATCH --qos=8gpus
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=outputs/logs/%x-%j.out
#SBATCH --error=outputs/logs/%x-%j.err

set -euo pipefail
project="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
interpreter="${PYTHON:-python}"
mode="${BACKBONE_MODE:-lora}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$project"
exec "$interpreter" -B scripts/worker_queue.py --backbone-mode "$mode" --output-dir "$project/outputs"

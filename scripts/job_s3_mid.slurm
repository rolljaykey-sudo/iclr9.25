#!/usr/bin/env bash
#SBATCH --job-name=comor-s3-mid14
#SBATCH --partition=sat3090
#SBATCH --qos=sat8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=outputs_stage3_mid/logs/%x-%j.out
#SBATCH --error=outputs_stage3_mid/logs/%x-%j.err

set -euo pipefail
mkdir -p outputs_stage3_mid/logs
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY7B="${PY7B:-${PYTHON:-python}}"
exec "$PY7B" -B scripts/run_s3_mid.py --mode "${MODE:-shared_mid14}" --datasets "${DATASETS:-mosi,sims}"

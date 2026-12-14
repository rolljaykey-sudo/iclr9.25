#!/usr/bin/env bash
#SBATCH --job-name=comor-v3-sat3090
#SBATCH --partition=sat3090
#SBATCH --qos=sat8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=outputs_stage3_v3/logs/%x-%j.out
#SBATCH --error=outputs_stage3_v3/logs/%x-%j.err

# On a fresh checkout, create outputs_stage3_v3/logs before submitting this script.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
mkdir -p outputs_stage3_v3/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="${PYTHON:-python}"
exec "$py" -B scripts/run_s3_v3.py --datasets "${DATASETS:-mosi,sims,simsv2,mosei}"

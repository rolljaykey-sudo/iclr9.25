#!/usr/bin/env bash
#SBATCH --job-name=comor-s3-mid14
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=sat3090
#SBATCH --qos=sat8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --chdir=/gpfs/work/cpt/jiachenhou23/CoMoR_v2
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage3_mid/logs/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage3_mid/logs/%x-%j.err

set -euo pipefail
mkdir -p /gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage3_mid/logs
cd /gpfs/work/cpt/jiachenhou23/CoMoR_v2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY7B="/gpfs/work/cpt/jiachenhou23/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python"
exec "$PY7B" -B scripts/run_s3_mid.py --mode "${MODE:-shared_mid14}" --datasets "${DATASETS:-mosi,sims}"

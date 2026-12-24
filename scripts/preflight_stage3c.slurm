#!/bin/bash
#SBATCH --job-name=v22-pf-s3c
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=sat3090
#SBATCH --qos=sat8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=28G
#SBATCH --time=00:30:00
#SBATCH --chdir=/gpfs/work/cpt/jiachenhou23/CoMoR_Tier1
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/CoMoR_Tier1/logs/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/CoMoR_Tier1/logs/%x-%j.err
set -euo pipefail
cd /gpfs/work/cpt/jiachenhou23/CoMoR_Tier1
PYTHON_BIN=/gpfs/work/cpt/jiachenhou23/CoMoR/01_core/MSE-Router/.venv-repro/bin/python
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME="$PWD/.cache/hf" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache/tmp-${SLURM_JOB_ID:-local}"
export CUDA_CACHE_PATH="$PWD/.cache/cuda" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"
for ctrl in independent_heads cosine_conflict js_conflict feature_router; do
  echo "=== REAL-6B PREFLIGHT: control=$ctrl ==="
  "$PYTHON_BIN" -B -u scripts/run.py preflight --dataset mosi --arch v2_2 --gate-mode log --router-variant full --control "$ctrl" --seed 1111
done

#!/bin/bash
#SBATCH --job-name=v22-pf-s3a
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=sat3090
#SBATCH --qos=sat8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --chdir=/gpfs/work/cpt/jiachenhou23/CoMoR_Tier1
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/CoMoR_Tier1/logs/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/CoMoR_Tier1/logs/%x-%j.err
set -euo pipefail
cd /gpfs/work/cpt/jiachenhou23/CoMoR_Tier1
PYTHON_BIN=/gpfs/work/cpt/jiachenhou23/CoMoR/01_core/MSE-Router/.venv-repro/bin/python
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME="$PWD/.cache/hf" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache/tmp-${SLURM_JOB_ID:-local}"
export CUDA_CACHE_PATH="$PWD/.cache/cuda" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"
echo "=== PREFLIGHT: simsv2 v2_2 log (microbatch=4, accum=4) ==="
/usr/bin/time -v "$PYTHON_BIN" -B -u scripts/run.py preflight --dataset simsv2 --arch v2_2 --gate-mode log --router-variant full --seed 1111 --microbatch 4 --accum 4
echo "=== PREFLIGHT: mosei v2_2 log (microbatch=4, accum=4) ==="
if ! /usr/bin/time -v "$PYTHON_BIN" -B -u scripts/run.py preflight --dataset mosei --arch v2_2 --gate-mode log --router-variant full --seed 1111 --microbatch 4 --accum 4; then
  echo "=== RETRY PREFLIGHT: mosei v2_2 log (microbatch=2, accum=8) ==="
  /usr/bin/time -v "$PYTHON_BIN" -B -u scripts/run.py preflight --dataset mosei --arch v2_2 --gate-mode log --router-variant full --seed 1111 --microbatch 2 --accum 8
fi

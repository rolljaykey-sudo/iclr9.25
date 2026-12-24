#!/bin/bash
#SBATCH --job-name=comor11
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu4090
#SBATCH --qos=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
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
# Forward --arch, --router-lr and --av-dropout unchanged. The CLI owns arch defaults.
action=train
case "${1:-}" in
    train|preflight|audit) action="$1"; shift ;;
esac
exec "$PYTHON_BIN" -B -u scripts/run.py "$action" "$@"

#!/bin/bash
#SBATCH --job-name=comor-s15
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --chdir=/gpfs/work/cpt/jiachenhou23/CoMoR_v2
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage15/logs/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage15/logs/%x-%j.err

set -euo pipefail
py=/gpfs/work/cpt/jiachenhou23/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
case "${PHASE:-screen}" in
  screen|confirm|text)
    args=(--phase "${PHASE:-screen}")
    if [[ -n "${DATASET:-}" ]]; then args+=(--dataset "$DATASET"); fi
    if [[ -n "${SEED:-}" ]]; then args+=(--seed "$SEED"); fi
    exec "$py" -B scripts/stage15_stepA_worker.py "${args[@]}" ;;
  teacher)
    exec "$py" -B scripts/build_7b_oof_stage15.py --dataset "${DATASET:?}" --worker ;;
  router)
    exec "$py" -B scripts/fit_router_stage15.py --dataset "${DATASET:?}" --seed "${SEED:?}" --joint-loss-weight "${JOINT_LOSS_WEIGHT:-0}" ;;
  preflight)
    exec "$py" -B scripts/preflight_stage15_gpu.py --dataset "${DATASET:?}" ;;
  *) echo "Unknown PHASE" >&2; exit 2 ;;
esac

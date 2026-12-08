#!/usr/bin/env bash
#SBATCH --job-name=comor-s3
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=sat3090
#SBATCH --qos=sat8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --chdir=/gpfs/work/cpt/jiachenhou23/CoMoR_v2
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
set -euo pipefail
project=/gpfs/work/cpt/jiachenhou23/CoMoR_v2
mkdir -p "$project/outputs_stage3/logs"
exec >>"$project/outputs_stage3/logs/${SLURM_JOB_ID:?}-${SLURM_ARRAY_TASK_ID:-0}.log" 2>&1
backbone=${BACKBONE:-qwen25_7b}
case "$backbone" in
  qwen25_7b) py=/gpfs/work/cpt/jiachenhou23/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python ;;
  qwen18) py=/gpfs/work/cpt/jiachenhou23/MSE-Adapter/.venv-repro/bin/python ;;
  *) echo "Unknown backbone $backbone" >&2; exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
args=("${COMMAND:-worker}" --phase "${PHASE:-3a}" --backbone "$backbone")
if [[ -n ${DATASET:-} ]]; then args+=(--dataset "$DATASET"); fi
if [[ -n ${VARIANT:-} ]]; then args+=(--variant "$VARIANT"); fi
if [[ -n ${PROTOCOL:-} ]]; then args+=(--protocol "$PROTOCOL"); fi
if [[ ${UNLOCK_TEST:-0} == 1 ]]; then args+=(--unlock-test); fi
exec "$py" -B "$project/scripts/run_s3.py" "${args[@]}"

#!/usr/bin/env bash
#SBATCH --job-name=comor-s2
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=sat3090
#SBATCH --qos=sat8gpus
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --chdir=/gpfs/work/cpt/jiachenhou23/CoMoR_v2
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage2/logs/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage2/logs/%x-%j.err
set -euo pipefail
# Supply --mem=64G for PHASE=prepare. GPU workers use prepared shards.
# Override --output/--error at submission if scheduler startup diagnostics are needed.
project=/gpfs/work/cpt/jiachenhou23/CoMoR_v2
py=/gpfs/work/cpt/jiachenhou23/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python
[[ ${PROTOCOL:-} =~ ^[a-f0-9]{64}$ ]]
out="$project/outputs_stage2/$PROTOCOL"
[[ "$(realpath "$out")" == "$out" && -f "$out/protocol.json" ]]
mkdir -p "$out/logs"
exec >>"$out/logs/${SLURM_JOB_ID:?}-${SLURM_ARRAY_TASK_ID:-0}.log" 2>&1
runtime="$out/.runtime/${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$runtime"
export TMPDIR="$runtime" XDG_CACHE_HOME="$runtime" HF_HOME="$runtime/hf" TORCH_HOME="$runtime/torch"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
args=(--protocol "$PROTOCOL")
if [[ -n ${TASK:-} ]]; then args+=(--task "$TASK"); else args+=(--phase "${PHASE:-valid}"); fi
if [[ -n ${DATASET:-} ]]; then args+=(--dataset "$DATASET"); fi
if [[ ${UNLOCK_TEST:-0} == 1 ]]; then args+=(--unlock-test); fi
exec "$py" -B "$project/scripts/worker_s2.py" "${args[@]}"

#!/usr/bin/env bash
#SBATCH --job-name=comor-s3-auto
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
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage3/logs/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage3/logs/%x-%j.err

set -euo pipefail

project=/gpfs/work/cpt/jiachenhou23/CoMoR_v2
mkdir -p "$project/outputs_stage3/logs"
cd "$project"

PROTO="${PROTOCOL:-cbf669060c7cab0592e35ce60f49b9dcd8690181c1e8fdcc1f451882b33a09b8}"
PY7B="/gpfs/work/cpt/jiachenhou23/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python"
PY18="/gpfs/work/cpt/jiachenhou23/MSE-Adapter/.venv-repro/bin/python"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

child=""
forward_term() {
  if [[ -n "$child" ]]; then
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
  fi
  exit 143
}
trap forward_term TERM INT

run_step() {
  "$@" &
  child=$!
  wait "$child"
  child=""
}

echo "=== AUTOPILOT START $(date -Is) HOST=$(hostname) JOB=${SLURM_JOB_ID:-none} PROTO=$PROTO ==="

# 1. Phase 3A: Qwen-1.8B then Qwen2.5-7B (publishes summary-valid/3a when all 3A tasks finish)
run_step "$PY18" -B "$project/scripts/run_s3.py" phase3a --backbone qwen18 --protocol "$PROTO"
run_step "$PY7B" -B "$project/scripts/run_s3.py" phase3a --backbone qwen25_7b --protocol "$PROTO"

# Ensure summary-valid/3a is published if all prerequisites are present
if [[ ! -f "$project/outputs_stage3/$PROTO/receipts/summary-valid/3a.json" ]]; then
  run_step "$PY7B" -B "$project/scripts/run_s3.py" summary-valid --phase 3a --protocol "$PROTO" || true
fi

# 2. Automatically advance to Phase 3B (MOSEI + CH-SIMS v2 across both backbones) if Phase 3A gate passed
SUMMARY_3A="$project/outputs_stage3/$PROTO/reports/3a/valid/summary.json"
if [[ -f "$SUMMARY_3A" ]] && "$PY7B" -c "import json,sys; sys.exit(0 if json.load(open('$SUMMARY_3A')).get('passed') is True else 1)"; then
  echo "=== PHASE 3A PASSED! ADVANCING AUTOMATICALLY TO PHASE 3B $(date -Is) ==="
  run_step "$PY7B" -B "$project/scripts/run_s3.py" prepare-probe --phase 3b --protocol "$PROTO"
  run_step "$PY18" -B "$project/scripts/run_s3.py" phase3b --backbone qwen18 --protocol "$PROTO"
  run_step "$PY7B" -B "$project/scripts/run_s3.py" phase3b --backbone qwen25_7b --protocol "$PROTO"
  if [[ ! -f "$project/outputs_stage3/$PROTO/receipts/summary-valid/3b.json" ]]; then
    run_step "$PY7B" -B "$project/scripts/run_s3.py" summary-valid --phase 3b --protocol "$PROTO" || true
  fi
else
  echo "=== PHASE 3A FINISHED WITHOUT AUTO-ADVANCE (see $SUMMARY_3A) $(date -Is) ==="
fi

echo "=== AUTOPILOT COMPLETE $(date -Is) ==="

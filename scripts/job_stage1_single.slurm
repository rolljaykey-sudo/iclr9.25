#!/bin/bash
#SBATCH --job-name=comor-v2
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=8gpus
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --chdir=/gpfs/work/cpt/jiachenhou23/CoMoR_v2
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs/logs/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs/logs/%x-%j.err

set -euo pipefail
: "${DATASET:?set DATASET to mosi or sims}" "${VARIANT:?set VARIANT}" "${SEED:?set SEED}" "${BACKBONE_MODE:?set BACKBONE_MODE to lora or frozen}"
project=/gpfs/work/cpt/jiachenhou23/CoMoR_v2
interpreter=/gpfs/work/cpt/jiachenhou23/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$project"
exec "$interpreter" -B scripts/run_stage1.py --dataset "$DATASET" --variant "$VARIANT" --seed "$SEED" --backbone-mode "$BACKBONE_MODE"
